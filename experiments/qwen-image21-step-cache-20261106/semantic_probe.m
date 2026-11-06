// Apple Vision semantic probe for the reviewed-tolerance-v1 semantic review
// (#169 ruling: composition, subject, text, artifacts, collapse; one-vote
// veto). This harness has no vision-language model (read_image refuses on
// naive-n0.5-flash), so the review uses the same engine PR #170's OCR evidence
// used — Apple Vision — plus image classification and a perceptual feature
// print, all objective and reproducible.
//
// Usage: semantic_probe <reference.png> <candidate.png> [top-k labels]
// Output: one JSON document on stdout.
//
// This tool is an *observer*: it never touches the model, the Metal locks or
// any tensor. Run it between measurements only (VN* requests may use the ANE).

#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Vision/Vision.h>
#import <CoreGraphics/CoreGraphics.h>

static CGImageRef LoadImage(NSString *path) {
    NSURL *url = [NSURL fileURLWithPath:path];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, NULL);
    if (!src) return NULL;
    CGImageRef image = CGImageSourceCreateImageAtIndex(src, 0, NULL);
    CFRelease(src);
    return image;
}

static NSDictionary *OCRForImage(CGImageRef image, NSError **outError) {
    VNRecognizeTextRequest *request = [[VNRecognizeTextRequest alloc] init];
    request.recognitionLevel = VNRequestTextRecognitionLevelAccurate;
    request.recognitionLanguages = @[@"zh-Hans", @"en-US"];
    request.usesLanguageCorrection = YES;
    VNImageRequestHandler *handler =
        [[VNImageRequestHandler alloc] initWithCGImage:image options:@{}];
    if (![handler performRequests:@[request] error:outError]) return nil;
    NSMutableArray *rows = [NSMutableArray array];
    for (VNRecognizedTextObservation *obs in request.results) {
        VNRecognizedText *best = [[obs topCandidates:1] firstObject];
        if (!best) continue;
        CGRect b = obs.boundingBox;  // Vision: origin bottom-left, normalized
        [rows addObject:@{
            @"text": best.string,
            @"confidence": @(best.confidence),
            @"box": @[@(b.origin.x), @(b.origin.y), @(b.size.width), @(b.size.height)],
        }];
    }
    return @{@"rows": rows};
}

static NSDictionary *LabelsForImage(CGImageRef image, NSInteger topK, NSError **outError) {
    VNClassifyImageRequest *request = [[VNClassifyImageRequest alloc] init];
    VNImageRequestHandler *handler =
        [[VNImageRequestHandler alloc] initWithCGImage:image options:@{}];
    if (![handler performRequests:@[request] error:outError]) return nil;
    NSMutableArray *rows = [NSMutableArray array];
    NSArray *results = request.results ?: @[];
    NSInteger limit = MIN(topK, (NSInteger)results.count);
    for (NSInteger i = 0; i < limit; i++) {
        VNClassificationObservation *obs = results[i];
        [rows addObject:@[obs.identifier, @(obs.confidence)]];
    }
    return @{@"rows": rows, @"total": @(results.count)};
}

static VNFeaturePrintObservation *PrintForImage(CGImageRef image, NSError **outError) {
    VNGenerateImageFeaturePrintRequest *request =
        [[VNGenerateImageFeaturePrintRequest alloc] init];
    VNImageRequestHandler *handler =
        [[VNImageRequestHandler alloc] initWithCGImage:image options:@{}];
    if (![handler performRequests:@[request] error:outError]) return nil;
    return (VNFeaturePrintObservation *)request.results.firstObject;
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc < 3) {
            fprintf(stderr, "usage: semantic_probe <reference.png> <candidate.png> [top-k]\n");
            return 2;
        }
        NSString *refPath = [NSString stringWithUTF8String:argv[1]];
        NSString *candPath = [NSString stringWithUTF8String:argv[2]];
        NSInteger topK = (argc >= 4) ? atoi(argv[3]) : 30;

        CGImageRef ref = LoadImage(refPath);
        CGImageRef cand = LoadImage(candPath);
        if (!ref || !cand) {
            fprintf(stderr, "failed to load images\n");
            return 2;
        }

        NSError *error = nil;
        NSDictionary *refOCR = OCRForImage(ref, &error);
        if (!refOCR) { fprintf(stderr, "reference OCR failed: %s\n", error.localizedDescription.UTF8String); return 2; }
        NSDictionary *candOCR = OCRForImage(cand, &error);
        if (!candOCR) { fprintf(stderr, "candidate OCR failed: %s\n", error.localizedDescription.UTF8String); return 2; }

        NSDictionary *refLabels = LabelsForImage(ref, topK, &error);
        if (!refLabels) { fprintf(stderr, "reference classification failed: %s\n", error.localizedDescription.UTF8String); return 2; }
        NSDictionary *candLabels = LabelsForImage(cand, topK, &error);
        if (!candLabels) { fprintf(stderr, "candidate classification failed: %s\n", error.localizedDescription.UTF8String); return 2; }

        VNFeaturePrintObservation *refPrint = PrintForImage(ref, &error);
        if (!refPrint) { fprintf(stderr, "reference feature print failed: %s\n", error.localizedDescription.UTF8String); return 2; }
        VNFeaturePrintObservation *candPrint = PrintForImage(cand, &error);
        if (!candPrint) { fprintf(stderr, "candidate feature print failed: %s\n", error.localizedDescription.UTF8String); return 2; }

        float distance = 0.0f;
        if (![candPrint computeDistance:&distance
              toFeaturePrintObservation:refPrint error:&error]) {
            fprintf(stderr, "feature-print distance failed: %s\n",
                    error.localizedDescription.UTF8String);
            return 2;
        }

        // Text parity: sorted (text) lists and normalized boxes.
        NSArray *(^SortedTexts)(NSDictionary *) = ^NSArray *(NSDictionary *ocr) {
            NSMutableArray *texts = [NSMutableArray array];
            for (NSDictionary *row in ocr[@"rows"]) [texts addObject:row[@"text"]];
            return [texts sortedArrayUsingSelector:@selector(compare:)];
        };
        NSArray *refTexts = SortedTexts(refOCR);
        NSArray *candTexts = SortedTexts(candOCR);

        // Label overlap on the union of the top-k sets.
        NSMutableSet *refSet = [NSMutableSet set];
        for (NSArray *row in refLabels[@"rows"]) [refSet addObject:row[0]];
        NSMutableSet *candSet = [NSMutableSet set];
        for (NSArray *row in candLabels[@"rows"]) [candSet addObject:row[0]];
        NSMutableSet *intersection = [refSet mutableCopy];
        [intersection intersectSet:candSet];
        NSMutableSet *unionSet = [refSet mutableCopy];
        [unionSet unionSet:candSet];
        double jaccard = unionSet.count ? (double)intersection.count / (double)unionSet.count : 1.0;

        NSDictionary *doc = @{
            @"engine": @"Apple Vision (VNRecognizeTextRequest accurate zh-Hans,en-US; "
                        @"VNClassifyImageRequest; VNGenerateImageFeaturePrintRequest)",
            @"reference": @{@"path": refPath, @"ocr": refOCR, @"labels": refLabels},
            @"candidate": @{@"path": candPath, @"ocr": candOCR, @"labels": candLabels},
            @"metrics": @{
                @"text_parity": @([refTexts isEqualToArray:candTexts]),
                @"reference_texts": refTexts,
                @"candidate_texts": candTexts,
                @"label_set_jaccard": @(jaccard),
                @"reference_label_count": @(refSet.count),
                @"candidate_label_count": @(candSet.count),
                @"feature_print_distance": @(distance),
            },
        };
        NSData *data = [NSJSONSerialization dataWithJSONObject:doc
                                                       options:NSJSONWritingPrettyPrinted
                                                         error:&error];
        if (!data) { fprintf(stderr, "json failed: %s\n", error.localizedDescription.UTF8String); return 2; }
        fwrite(data.bytes, 1, data.length, stdout);
        fputc('\n', stdout);
        CGImageRelease(ref);
        CGImageRelease(cand);
        return 0;
    }
}
