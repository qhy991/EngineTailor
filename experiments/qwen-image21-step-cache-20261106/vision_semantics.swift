// Vision-axis semantic evidence for one image (#195 round 10).
//
// The worker model has no image input, so the per-case semantic review cannot
// be a direct visual inspection.  This tool collects the strongest objective
// signals Vision exposes on macOS for the five dimensions the owner ruling
// names -- 构图 (composition), 主体 (subject), 文字 (text), 伪影 (artifacts),
// 崩坏 (collapse) -- and writes one JSON per image plus binary sidecars the
// Python layer compares between stock and candidate arms:
//
//   * OCR            -> text correctness / legibility / location
//   * classification -> subject category stability (ImageNet top-k)
//   * feature print  -> deep semantic embedding; official pairwise distance
//   * foreground mask-> subject silhouette + composition (binary IoU)
//   * saliency       -> informative regions (map correlation, object boxes)
//   * aesthetics     -> utility/failure-aware overall score (degradation)
//
// Pure CPU, no Metal, never part of a timed measurement.
//
// Build:  DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
//         xcrun --sdk macosx swiftc -O vision_semantics.swift -o vision_semantics
// Usage:  vision_semantics --image a.png --out a.json \
//                           [--reference stock.png] \
//                           --mask-out a-mask.png --saliency-out a-sal.png

import CoreGraphics
import CoreImage
import CoreVideo
import Foundation
import ImageIO
import UniformTypeIdentifiers
import Vision

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

func boxDict(_ box: CGRect) -> [String: Double] {
    // Vision boxes are normalized with origin at bottom-left; emit both forms.
    return [
        "x": Double(box.origin.x),
        "y_top_left": Double(1.0 - box.origin.y - box.size.height),
        "w": Double(box.size.width),
        "h": Double(box.size.height),
    ]
}

/// Write an 8-bit single-channel bitmap as a PNG with exact byte content.
func writeGrayPNG(width: Int, height: Int, bytes: [UInt8],
                  bytesPerRow: Int, to path: String) -> Bool {
    guard let provider = CGDataProvider(data: Data(bytes) as CFData) else { return false }
    guard let image = CGImage(
        width: width,
        height: height,
        bitsPerComponent: 8,
        bitsPerPixel: 8,
        bytesPerRow: bytesPerRow,
        space: CGColorSpace(name: CGColorSpace.linearGray)!,
        bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
        provider: provider,
        decode: nil,
        shouldInterpolate: false,
        intent: .defaultIntent
    ) else { return false }
    guard let destination = CGImageDestinationCreateWithURL(
        URL(fileURLWithPath: path) as CFURL, UTType.png.identifier as CFString, 1, nil
    ) else { return false }
    CGImageDestinationAddImage(destination, image, nil)
    return CGImageDestinationFinalize(destination)
}

/// Binary foreground mask from a labelled instance-mask pixel buffer.
/// Returns (width, height, bytesPerRow, binary bytes, format fourcc).
func binaryMask(from pixelBuffer: CVPixelBuffer)
    -> (Int, Int, Int, [UInt8], UInt32, String)? {
    let format = CVPixelBufferGetPixelFormatType(pixelBuffer)
    let formatName: String
    switch format {
    case kCVPixelFormatType_OneComponent8: formatName = "L008/uint8"
    case kCVPixelFormatType_OneComponent10: formatName = "L010/uint10"
    case kCVPixelFormatType_OneComponent12: formatName = "L012/uint12"
    case kCVPixelFormatType_OneComponent16: formatName = "L016/uint16"
    case kCVPixelFormatType_OneComponent16Half: formatName = "L00h/float16"
    case kCVPixelFormatType_OneComponent32Float: formatName = "L00f/float32"
    default: formatName = "unknown(\(format))"   // 'L008' as fourcc
    }

    CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
    let width = CVPixelBufferGetWidth(pixelBuffer)
    let height = CVPixelBufferGetHeight(pixelBuffer)
    let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)

    var out = [UInt8](repeating: 0, count: width * height)
    var foreground = 0

    func store(_ row: Int, _ column: Int, _ value: Bool) {
        if value {
            out[row * width + column] = 255
            foreground += 1
        }
    }

    switch format {
    case kCVPixelFormatType_OneComponent8:
        let p = base.assumingMemoryBound(to: UInt8.self)
        for row in 0..<height {
            let start = row * bytesPerRow
            for column in 0..<width { store(row, column, p[start + column] != 0) }
        }
    case kCVPixelFormatType_OneComponent10,
         kCVPixelFormatType_OneComponent12,
         kCVPixelFormatType_OneComponent16:
        let p = base.assumingMemoryBound(to: UInt16.self)
        for row in 0..<height {
            let start = row * bytesPerRow / MemoryLayout<UInt16>.size
            for column in 0..<width { store(row, column, p[start + column] != 0) }
        }
    case kCVPixelFormatType_OneComponent16Half:
        let p = base.assumingMemoryBound(to: UInt16.self)
        for row in 0..<height {
            let start = row * bytesPerRow / MemoryLayout<UInt16>.size
            for column in 0..<width { store(row, column, p[start + column] != 0) }
        }
    case kCVPixelFormatType_OneComponent32Float:
        let p = base.assumingMemoryBound(to: Float32.self)
        for row in 0..<height {
            let start = row * bytesPerRow / MemoryLayout<Float32>.size
            for column in 0..<width { store(row, column, p[start + column] > 0.5) }
        }
    default:
        return nil
    }

    let total = max(1, width * height)
    _ = Double(foreground) / Double(total)
    return (width, height, bytesPerRow, out, format, formatName)
}

/// Saliency heat map (float32, ~[0,1]) to an 8-bit PNG, min-max normalised.
/// Pearson correlation is invariant to the per-map affine scale, so this
/// quantisation does not bias the between-arm comparison.
func saliencyGrayPNG(from pixelBuffer: CVPixelBuffer, to path: String)
    -> (String, Double, Double, Int, Int)? {
    CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
    let format = CVPixelBufferGetPixelFormatType(pixelBuffer)
    let width = CVPixelBufferGetWidth(pixelBuffer)
    let height = CVPixelBufferGetHeight(pixelBuffer)
    let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)

    var values = [Double]()
    values.reserveCapacity(width * height)
    let pixelsPerRow = max(1, bytesPerRow / 4)
    if format == kCVPixelFormatType_OneComponent32Float {
        let p = base.assumingMemoryBound(to: Float32.self)
        for row in 0..<height {
            let start = row * pixelsPerRow
            for column in 0..<width { values.append(Double(p[start + column])) }
        }
    } else {
        return nil
    }
    guard let low = values.min(), let high = values.max() else { return nil }
    let span = max(high - low, 1e-12)
    var out = [UInt8](repeating: 0, count: width * height)
    for (index, value) in values.enumerated() {
        let unit = min(1.0, max(0.0, (value - low) / span))
        out[index] = UInt8((unit * 255.0).rounded())
    }
    let ok = writeGrayPNG(width: width, height: height, bytes: out,
                          bytesPerRow: width, to: path)
    return ok ? (formatName(for: format), low, high, width, height) : nil
}

func formatName(for format: OSType) -> String {
    switch format {
    case kCVPixelFormatType_OneComponent8: return "L008/uint8"
    case kCVPixelFormatType_OneComponent10: return "L010/uint10"
    case kCVPixelFormatType_OneComponent12: return "L012/uint12"
    case kCVPixelFormatType_OneComponent16: return "L016/uint16"
    case kCVPixelFormatType_OneComponent16Half: return "L00h/float16"
    case kCVPixelFormatType_OneComponent32Float: return "L00f/float32"
    default: return "unknown(\(format))"
    }
}

// --------------------------------------------------------------------------
// Arguments
// --------------------------------------------------------------------------
var imagePath: String?
var referencePath: String?
var outPath: String?
var maskPath: String?
var saliencyPath: String?
var index = 1
while index < CommandLine.arguments.count {
    let argument = CommandLine.arguments[index]
    func takeValue() -> String {
        index += 1
        guard index < CommandLine.arguments.count else { fail("missing value for \(argument)") }
        return CommandLine.arguments[index]
    }
    switch argument {
    case "--image": imagePath = takeValue()
    case "--reference": referencePath = takeValue()
    case "--out": outPath = takeValue()
    case "--mask-out": maskPath = takeValue()
    case "--saliency-out": saliencyPath = takeValue()
    default: fail("unknown argument: \(argument)")
    }
    index += 1
}
guard let imagePath = imagePath else { fail("--image is required") }
guard let outPath = outPath else { fail("--out is required") }

guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: imagePath) as CFURL, nil),
      let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
    fail("cannot decode image: \(imagePath)")
}
let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])

// --------------------------------------------------------------------------
// OCR (文字)
// --------------------------------------------------------------------------
var ocrRows: [[String: Any]] = []
var ocrError: String?
do {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true
    request.recognitionLanguages = ["zh-Hans", "en-US"]
    try handler.perform([request])
    for observation in request.results ?? [] {
        guard let candidate = observation.topCandidates(1).first else { continue }
        ocrRows.append([
            "text": candidate.string,
            "confidence": Double(candidate.confidence),
            "bbox": boxDict(observation.boundingBox),
        ])
    }
} catch {
    ocrError = "\(error)"
}

// --------------------------------------------------------------------------
// Classification (主体 category, ImageNet)
// --------------------------------------------------------------------------
var classificationRows: [[String: Any]] = []
var classificationError: String?
do {
    let request = VNClassifyImageRequest()
    try handler.perform([request])
    classificationRows = (request.results ?? [])
        .sorted { $0.confidence > $1.confidence }
        .prefix(10)
        .map { ["identifier": $0.identifier, "confidence": Double($0.confidence)] }
} catch {
    classificationError = "\(error)"
}

// --------------------------------------------------------------------------
// Feature print (主体 semantic embedding + official distance)
// --------------------------------------------------------------------------
var featurePrint: [String: Any] = ["available": false]
var featurePrintError: String?
do {
    let request = VNGenerateImageFeaturePrintRequest()
    try handler.perform([request])
    if let observation = request.results?.first {
        var row: [String: Any] = [
            "available": true,
            "element_count": observation.elementCount,
            "element_type": elementTypeDescription(observation.elementType),
            "data_base64": observation.data.base64EncodedString(),
        ]
        if let referencePath = referencePath,
           let refSource = CGImageSourceCreateWithURL(
               URL(fileURLWithPath: referencePath) as CFURL, nil),
           let refImage = CGImageSourceCreateImageAtIndex(refSource, 0, nil) {
            let refHandler = VNImageRequestHandler(cgImage: refImage, options: [:])
            let refRequest = VNGenerateImageFeaturePrintRequest()
            try refHandler.perform([refRequest])
            if let refObservation = refRequest.results?.first {
                var distance: Float = 0
                do {
                    try observation.computeDistance(&distance, to: refObservation)
                    row["reference"] = referencePath
                    row["distance_to_reference"] = Double(distance)
                } catch {
                    row["distance_error"] = "\(error)"
                }
            } else {
                row["distance_error"] = "reference produced no feature print"
            }
        }
        featurePrint = row
    } else {
        featurePrintError = "no feature print returned"
    }
} catch {
    featurePrintError = "\(error)"
}

func elementTypeDescription(_ type: VNElementType) -> String {
    switch type {
    case .float: return "float32"
    case .double: return "float64"
    default: return "unknown(\(type.rawValue))"
    }
}

// --------------------------------------------------------------------------
// Foreground instance mask (主体 silhouette + 构图)
// --------------------------------------------------------------------------
var foreground: [String: Any] = ["available": false]
var foregroundError: String?
if #available(macOS 14.0, *) {
    do {
        let request = VNGenerateForegroundInstanceMaskRequest()
        try handler.perform([request])
        if let observation = request.results?.first {
            let instanceMask = observation.instanceMask
            var row: [String: Any] = [
                "available": true,
                "instance_count": observation.allInstances.count,
                "instance_mask_format": formatName(
                    for: CVPixelBufferGetPixelFormatType(instanceMask)),
                "instance_mask_width": CVPixelBufferGetWidth(instanceMask),
                "instance_mask_height": CVPixelBufferGetHeight(instanceMask),
            ]

            // Preferred: a guaranteed float32 mask of the selected instances.
            var selected: CVPixelBuffer?
            var selectedError: String?
            do {
                selected = try observation.generateMask(forInstances: observation.allInstances)
            } catch {
                selectedError = "\(error)"
            }
            let candidate: CVPixelBuffer? = selected ?? instanceMask
            if let pixelBuffer = candidate,
               let (width, height, _, bytes, _, maskFormatName) =
                    binaryMask(from: pixelBuffer) {
                let foregroundCount = bytes.reduce(0) { $0 + ($1 > 0 ? 1 : 0) }
                row["mask_width"] = width
                row["mask_height"] = height
                row["mask_format"] = maskFormatName
                row["coverage"] = Double(foregroundCount) / Double(max(1, width * height))
                if let maskPath = maskPath,
                   writeGrayPNG(width: width, height: height, bytes: bytes,
                                bytesPerRow: width, to: maskPath) {
                    row["mask_path"] = maskPath
                }
            } else {
                row["mask_error"] = selectedError
                    ?? "cannot decode instance mask (format \(formatName(for: CVPixelBufferGetPixelFormatType(instanceMask))))"
            }
            foreground = row
        } else {
            foregroundError = "no foreground instance returned"
        }
    } catch {
        foregroundError = "\(error)"
    }
} else {
    foregroundError = "requires macOS 14+"
}

// --------------------------------------------------------------------------
// Attention saliency (构图 / 伪影: where the image is informative)
// --------------------------------------------------------------------------
var saliency: [String: Any] = ["available": false]
var saliencyError: String?
do {
    let request = VNGenerateAttentionBasedSaliencyImageRequest()
    try handler.perform([request])
    if let observation = request.results?.first {
        var row: [String: Any] = [
            "available": true,
            "salient_object_count": observation.salientObjects?.count ?? 0,
            "salient_objects": (observation.salientObjects ?? []).map {
                boxDict($0.boundingBox)
            },
        ]
        let pixelBuffer = observation.pixelBuffer
        row["heat_format"] = formatName(
            for: CVPixelBufferGetPixelFormatType(pixelBuffer))
        if let saliencyPath = saliencyPath,
           let (format, low, high, width, height) =
                saliencyGrayPNG(from: pixelBuffer, to: saliencyPath) {
            row["heat_format_read"] = format
            row["heat_min"] = low
            row["heat_max"] = high
            row["heat_width"] = width
            row["heat_height"] = height
            row["saliency_path"] = saliencyPath
        } else {
            row["saliency_error"] = "cannot decode saliency heat map"
        }
        saliency = row
    } else {
        saliencyError = "no saliency observation returned"
    }
} catch {
    saliencyError = "\(error)"
}

// --------------------------------------------------------------------------
// Aesthetics (崩坏: utility/failure-aware overall score)
// --------------------------------------------------------------------------
var aesthetics: [String: Any] = ["available": false]
var aestheticsError: String?
if #available(macOS 15.0, *) {
    do {
        let request = VNCalculateImageAestheticsScoresRequest()
        try handler.perform([request])
        if let observation = request.results?.first {
            aesthetics = [
                "available": true,
                "overall_score": Double(observation.overallScore),
                "is_utility": observation.isUtility,
            ]
        } else {
            aestheticsError = "no aesthetics observation returned"
        }
    } catch {
        aestheticsError = "\(error)"
    }
} else {
    aestheticsError = "requires macOS 15+"
}

// --------------------------------------------------------------------------
// JSON
// --------------------------------------------------------------------------
let payload: [String: Any] = [
    "schema_version": 2,
    "kind": "qwen-image21.vision-semantic-evidence",
    "image": imagePath,
    "image_width": cgImage.width,
    "image_height": cgImage.height,
    "ocr": ocrRows,
    "ocr_count": ocrRows.count,
    "ocr_error": ocrError ?? NSNull(),
    "classifications": classificationRows,
    "classification_error": classificationError ?? NSNull(),
    "feature_print": featurePrint,
    "feature_print_error": featurePrintError ?? NSNull(),
    "foreground": foreground,
    "foreground_error": foregroundError ?? NSNull(),
    "saliency": saliency,
    "saliency_error": saliencyError ?? NSNull(),
    "aesthetics": aesthetics,
    "aesthetics_error": aestheticsError ?? NSNull(),
]

do {
    let data = try JSONSerialization.data(withJSONObject: payload,
                                          options: [.prettyPrinted, .sortedKeys])
    try data.write(to: URL(fileURLWithPath: outPath), options: .atomic)
} catch {
    fail("cannot write \(outPath): \(error)")
}
print("wrote \(outPath)")
