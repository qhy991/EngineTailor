# Glue + attn_res dispatch census, e100k verify cycle (T1 named shader timeline, base 0d6d3c06)

Source: `runs/native-s3-kernel-attribution-a/evidence/attrib-e100k.json` (`names`, classes glue + attn_res).
Per-dispatch time is ~1.1–5.4 µs kernel + ~2.2 µs in-buffer non-kernel (T1 R2).

| family | dispatches/cycle | distinct names |
|---|---|---|
| mlx compiled elementwise | 410 | 17 |
| mlx strided/general copy | 246 | 22 |
| et_inkling2_rms_fused | 159 | 3 |
| et_inkling2_conv_window | 141 | 2 |
| mlx gather | 128 | 4 |
| et_inkling2_l2_clip | 120 | 5 |
| mlx rms_norm | 81 | 2 |
| mlx reduction | 76 | 1 |
| omlx_inkling2_attn_res_2_1 | 33 | 1 |
| omlx_inkling2_attn_res_3_1 | 31 | 1 |
| omlx_inkling2_attn_res_1_4 | 24 | 1 |
| omlx_inkling2_attn_res_1_1 | 13 | 1 |
| omlx_inkling2_attn_res_4_1 | 11 | 1 |
| omlx_inkling2_attn_res_3_3 | 3 | 1 |
| omlx_inkling2_attn_res_2_3 | 3 | 1 |
| other: argmax_float32 | 3 | 1 |
| other: vn_Tanhfloat32float32 | 3 | 1 |
| other: vsn_Dividefloat32 | 3 | 1 |
| other: vsn_Multiplyfloat32 | 3 | 1 |
| other: scatterbfloat16int64_none_4_updc_true_nw | 3 | 1 |
| other: rope_bfloat16_ | 3 | 1 |
| other: vv_Addbfloat16 | 3 | 1 |
| other: vvn_Addfloat32 | 2 | 1 |
| other: scatterbfloat16int64_none_4_updc_false_n | 2 | 1 |
| other: vvn_Addbfloat16 | 2 | 1 |
| other: v_Tanhfloat32float32 | 2 | 1 |
| other: vvn_Multiplybfloat16 | 2 | 1 |
| other: g3_Multiplyfloat32 | 1 | 1 |
| omlx_inkling2_attn_res_4_3 | 1 | 1 |
| omlx_inkling2_attn_res_1_3 | 1 | 1 |
| other: g2_Addfloat32 | 1 | 1 |
| other: g2_Multiplyfloat32 | 1 | 1 |
| other: vs_Multiplyfloat32 | 1 | 1 |
| other: vv_BitwiseAndbool_ | 1 | 1 |
| other: vs_GreaterEqualint32 | 1 | 1 |
| other: vs_Addint32 | 1 | 1 |
| other: vv_Multiplybfloat16 | 0 | 1 |
| other: v_Sigmoidfloat32float32 | 0 | 1 |
| other: sv_Subtractbfloat16 | 0 | 1 |
| other: vs_Dividefloat32 | 0 | 1 |
| other: rope_single_bfloat16_ | 0 | 1 |
| other: vs_Maximumfloat32 | 0 | 1 |
| other: vs_Addfloat32 | 0 | 1 |
| other: v_Logfloat32float32 | 0 | 1 |
| other: arangeuint32 | 0 | 1 |
| other: arangeint32 | 0 | 1 |
| other: ss_Subtractint32 | 0 | 1 |
| other: vs_Lessint32 | 0 | 1 |

| dispatches/cycle | mean µs | class | kernel (truncated) |
|---|---|---|---|
| 94.3 | 1.5 | glue | `custom_kernel_et_inkling2_conv_window__2304_float_float_float_bfloat16_t_float` |
| 87.3 | 1.4 | glue | `custom_kernel_et_inkling2_rms_fused__float_float_bfloat16_t_2304_1_float_bfloat16_t_floatc` |
| 77.3 | 1.9 | glue | `rmsfloat32` |
| 75.9 | 2.0 | glue | `col_reduce_small_1_reduce_sumfloat32` |
| 66.7 | 1.3 | glue | `gather_frontfloat32_uint32_int_1` |
| 57.3 | 1.2 | glue | `gather_frontbfloat16_uint32_int_2` |
| 54.2 | 1.2 | glue | `g3_copybfloat16bfloat16` |
| 48.2 | 2.2 | glue | `Ef4IAsTypeAFf4IBroadcastBGf4IDivideEFHf4ITanhGIf4IMultiplyHFJf4ISigmoidEKf4IMultiplyIJLf4I` |
| 47.1 | 1.6 | glue | `custom_kernel_et_inkling2_rms_fused__bfloat16_t_float_bfloat16_t_128_0_bfloat16_t_floatc_f` |
| 47.0 | 1.5 | glue | `custom_kernel_et_inkling2_conv_window__1024_float_float_float_bfloat16_t_float` |
| 45.9 | 1.4 | glue | `Cf4IAsTypeADf4IBroadcastBEf4OMultiplyCD_VV_V2f4_11160318154034397263_strided_2` |
| 41.9 | 1.4 | glue | `CV2IAsTypeBDV2IBroadcastCEV2OMultiplyAD_VV_V2f4_11160318154034397263_strided_2` |
| 40.1 | 1.3 | glue | `custom_kernel_et_inkling2_l2_clip__bfloat16_t_16_0_24_72_3_0_1_bfloat16_t_bfloat16_t_float` |
| 39.0 | 1.2 | glue | `BV2IAsTypeACf4OAsTypeB_V_f4_11160318154034397263_contiguous` |
| 34.7 | 1.3 | glue | `Cf4IAsTypeADf4IAsTypeBEf4ISigmoidDFf4IMultiplyCEGV2OAsTypeF_VV_V2V2_11160318154034397263_s` |
| 33.6 | 1.2 | glue | `custom_kernel_et_inkling2_l2_clip__bfloat16_t_128_1_24_72_3_0_1_bfloat16_t_bfloat16_t_floa` |
| 33.1 | 4.8 | attn_res | `custom_kernel_omlx_inkling2_attn_res_2_1__2304_1_256_float_float_float_float_floatc_float` |
| 31.8 | 1.3 | glue | `Jf4IBroadcastAKf4IMultiplyJBLf4IBroadcastCMf4IMultiplyLDNf4IAddKMOf4IBroadcastEPf4IMultipl` |
| 31.5 | 1.1 | glue | `gg3_copybfloat16bfloat16` |
| 30.9 | 5.4 | attn_res | `custom_kernel_omlx_inkling2_attn_res_3_1__2304_1_256_float_float_float_float_float_floatc_` |
| 30.5 | 1.2 | glue | `custom_kernel_et_inkling2_l2_clip__bfloat16_t_128_1_8_24_3_0_0_bfloat16_t_floatc_floatc_fl` |
| 30.3 | 1.2 | glue | `Kf4IAsTypeALf4IMultiplyBCMf4IMultiplyDENf4IAddLMOf4IBroadcastFPf4IMultiplyOGQf4IAddNPRf4IB` |
| 28.7 | 1.2 | glue | `g2_copybfloat16bfloat16` |
| 28.4 | 1.3 | glue | `Cf4IBroadcastADf4OMultiplyCB_VV_f4f4_11160318154034397263_strided_2` |
| 25.5 | 1.2 | glue | `If4IAddBCJf4IMultiplyDEKf4IAddIJLf4IBroadcastFMf4IMultiplyLGNf4IAddKMOV2IAsTypeNPf4IAsType` |
| 25.1 | 1.3 | glue | `custom_kernel_et_inkling2_rms_fused__bfloat16_t_float_float_2304_0_bfloat16_t_floatc_float` |
| 24.7 | 2.4 | glue | `v_copybfloat16float32` |
| 24.1 | 8.2 | attn_res | `custom_kernel_omlx_inkling2_attn_res_1_4__2304_4_256_float_float_float_floatc_float` |
| 23.9 | 2.7 | glue | `gg2_copybfloat16bfloat16` |
| 23.9 | 1.2 | glue | `gg2_copyfloat32float32` |
