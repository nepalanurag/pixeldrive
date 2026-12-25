#include "pixeldrive_core.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define PD_HAS_NEON 1
#else
#define PD_HAS_NEON 0
#endif

#ifdef __ANDROID__
#include <android/bitmap.h>
#include <android/log.h>
#include <jni.h>
#endif

namespace pixeldrive {

namespace {

inline uint8_t clamp_u8(int v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

inline uint8_t luma_bt601(int r, int g, int b) {
    return static_cast<uint8_t>((77 * r + 150 * g + 29 * b) >> 8);
}

void extract_luma_from_rgba(
    const uint8_t* rgba,
    int w,
    int h,
    int stride,
    uint8_t* out_gray,
    int gray_w,
    int gray_h) {
    if (!rgba || !out_gray || w <= 0 || h <= 0 || gray_w <= 0 || gray_h <= 0) return;
    for (int gy = 0; gy < gray_h; ++gy) {
        const int y0 = (gy * h) / gray_h;
        const int y1 = std::min(h, std::max(y0 + 1, ((gy + 1) * h) / gray_h));
        for (int gx = 0; gx < gray_w; ++gx) {
            const int x0 = (gx * w) / gray_w;
            const int x1 = std::min(w, std::max(x0 + 1, ((gx + 1) * w) / gray_w));
            uint32_t sum = 0;
            uint32_t count = 0;
            for (int y = y0; y < y1; ++y) {
                const uint8_t* row = rgba + static_cast<size_t>(y) * static_cast<size_t>(stride);
                int x = x0;
#if PD_HAS_NEON
                const uint8x8_t wr = vdup_n_u8(77);
                const uint8x8_t wg = vdup_n_u8(150);
                const uint8x8_t wb = vdup_n_u8(29);
                uint32x4_t acc = vdupq_n_u32(0);
                for (; x + 8 <= x1; x += 8) {
                    const uint8x8x4_t px = vld4_u8(row + x * 4);
                    uint16x8_t luma = vmull_u8(px.val[0], wr);
                    luma = vmlal_u8(luma, px.val[1], wg);
                    luma = vmlal_u8(luma, px.val[2], wb);
                    acc = vpadalq_u16(acc, vshrq_n_u16(luma, 8));
                    count += 8;
                }
                sum += vaddvq_u32(acc);
#endif
                for (; x < x1; ++x) {
                    const uint8_t* p = row + x * 4;
                    sum += luma_bt601(p[0], p[1], p[2]);
                    ++count;
                }
            }
            out_gray[gy * gray_w + gx] = count == 0 ? 0 : static_cast<uint8_t>(sum / count);
        }
    }
}

} // namespace

void downscale_rgba_to_scaled_and_luma(
    const uint8_t* src_rgba,
    int src_w,
    int src_h,
    int src_stride,
    uint8_t* dst_rgba,
    int dst_w,
    int dst_h,
    int dst_stride,
    uint8_t* out_gray,
    int gray_w,
    int gray_h) {
    if (!src_rgba || !dst_rgba || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return;

    if (src_w == dst_w && src_h == dst_h) {
        if (dst_rgba != src_rgba) {
            const size_t row_bytes = static_cast<size_t>(src_w) * 4;
            for (int y = 0; y < src_h; ++y) {
                std::memcpy(
                    dst_rgba + static_cast<size_t>(y) * static_cast<size_t>(dst_stride),
                    src_rgba + static_cast<size_t>(y) * static_cast<size_t>(src_stride),
                    row_bytes);
            }
        }
        if (out_gray && gray_w > 0 && gray_h > 0) {
            extract_luma_from_rgba(dst_rgba, dst_w, dst_h, dst_stride, out_gray, gray_w, gray_h);
        }
        return;
    }

    // Precompute horizontal source indices and 8-bit fractional weights for bilinear resize.
    std::vector<int> sx0(static_cast<size_t>(dst_w));
    std::vector<int> sx1(static_cast<size_t>(dst_w));
    std::vector<int> fx(static_cast<size_t>(dst_w));
    const float scale_x = (dst_w == 1) ? 0.0f : static_cast<float>(src_w - 1) / static_cast<float>(dst_w - 1);
    const float scale_y = (dst_h == 1) ? 0.0f : static_cast<float>(src_h - 1) / static_cast<float>(dst_h - 1);

    for (int dx = 0; dx < dst_w; ++dx) {
        const float src_x = dx * scale_x;
        const int x0 = std::clamp(static_cast<int>(src_x), 0, src_w - 1);
        const int x1 = std::min(x0 + 1, src_w - 1);
        sx0[dx] = x0 * 4;
        sx1[dx] = x1 * 4;
        fx[dx] = static_cast<int>((src_x - static_cast<float>(x0)) * 256.0f + 0.5f);
    }

    for (int dy = 0; dy < dst_h; ++dy) {
        const float src_y = dy * scale_y;
        const int y0 = std::clamp(static_cast<int>(src_y), 0, src_h - 1);
        const int y1 = std::min(y0 + 1, src_h - 1);
        const int fy = static_cast<int>((src_y - static_cast<float>(y0)) * 256.0f + 0.5f);
        const int ify = 256 - fy;

        const uint8_t* row0 = src_rgba + static_cast<size_t>(y0) * static_cast<size_t>(src_stride);
        const uint8_t* row1 = src_rgba + static_cast<size_t>(y1) * static_cast<size_t>(src_stride);
        uint8_t* out_row = dst_rgba + static_cast<size_t>(dy) * static_cast<size_t>(dst_stride);

        for (int dx = 0; dx < dst_w; ++dx) {
            const int o0 = sx0[dx];
            const int o1 = sx1[dx];
            const int wx = fx[dx];
            const int iwx = 256 - wx;
            const int w00 = iwx * ify;
            const int w10 = wx * ify;
            const int w01 = iwx * fy;
            const int w11 = wx * fy;
            uint8_t* dst = out_row + dx * 4;
            for (int c = 0; c < 4; ++c) {
                const int val = (row0[o0 + c] * w00 + row0[o1 + c] * w10 +
                                 row1[o0 + c] * w01 + row1[o1 + c] * w11 + 32768) >> 16;
                dst[c] = clamp_u8(val);
            }
        }
    }

    if (out_gray && gray_w > 0 && gray_h > 0) {
        // Compute luma directly from the smaller bilinear-filtered destination buffer (faster & smoother).
        extract_luma_from_rgba(dst_rgba, dst_w, dst_h, dst_stride, out_gray, gray_w, gray_h);
    }
}

float frame_diff_mae(const uint8_t* prev, const uint8_t* curr, size_t n) {
    if (!prev || !curr || n == 0) return 0.0f;
    uint64_t sum = 0;
    size_t i = 0;
#if PD_HAS_NEON
    uint32x4_t acc = vdupq_n_u32(0);
    for (; i + 16 <= n; i += 16) {
        const uint8x16_t a = vld1q_u8(prev + i);
        const uint8x16_t b = vld1q_u8(curr + i);
        const uint8x16_t diff = vabdq_u8(a, b);
        acc = vpadalq_u16(acc, vpaddlq_u8(diff));
    }
    sum += static_cast<uint64_t>(vaddvq_u32(acc));
#endif
    for (; i < n; ++i) {
        const int d = static_cast<int>(curr[i]) - static_cast<int>(prev[i]);
        sum += static_cast<uint64_t>(d < 0 ? -d : d);
    }
    return static_cast<float>(sum) / static_cast<float>(n);
}

} // namespace pixeldrive

#ifdef __ANDROID__
extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_pixeldrive_agent_nativecore_NativeCore_nativeDownscaleAndLuma(
    JNIEnv* env,
    jclass /* clazz */,
    jobject src_bitmap,
    jobject dst_bitmap,
    jbyteArray out_gray36x64) {
    if (!src_bitmap || !dst_bitmap || !out_gray36x64) return JNI_FALSE;
    AndroidBitmapInfo src_info{};
    AndroidBitmapInfo dst_info{};
    if (AndroidBitmap_getInfo(env, src_bitmap, &src_info) != ANDROID_BITMAP_RESULT_SUCCESS ||
        AndroidBitmap_getInfo(env, dst_bitmap, &dst_info) != ANDROID_BITMAP_RESULT_SUCCESS) {
        return JNI_FALSE;
    }
    if (src_info.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        dst_info.format != ANDROID_BITMAP_FORMAT_RGBA_8888) {
        return JNI_FALSE;
    }
    const jsize gray_len = env->GetArrayLength(out_gray36x64);
    if (gray_len < static_cast<jsize>(pixeldrive::kLumaSize)) return JNI_FALSE;

    void* src_px = nullptr;
    void* dst_px = nullptr;
    if (AndroidBitmap_lockPixels(env, src_bitmap, &src_px) != ANDROID_BITMAP_RESULT_SUCCESS || !src_px) {
        return JNI_FALSE;
    }
    if (AndroidBitmap_lockPixels(env, dst_bitmap, &dst_px) != ANDROID_BITMAP_RESULT_SUCCESS || !dst_px) {
        AndroidBitmap_unlockPixels(env, src_bitmap);
        return JNI_FALSE;
    }
    jbyte* gray_ptr = env->GetByteArrayElements(out_gray36x64, nullptr);
    if (!gray_ptr) {
        AndroidBitmap_unlockPixels(env, dst_bitmap);
        AndroidBitmap_unlockPixels(env, src_bitmap);
        return JNI_FALSE;
    }

    pixeldrive::downscale_rgba_to_scaled_and_luma(
        static_cast<const uint8_t*>(src_px),
        static_cast<int>(src_info.width),
        static_cast<int>(src_info.height),
        static_cast<int>(src_info.stride),
        static_cast<uint8_t*>(dst_px),
        static_cast<int>(dst_info.width),
        static_cast<int>(dst_info.height),
        static_cast<int>(dst_info.stride),
        reinterpret_cast<uint8_t*>(gray_ptr),
        pixeldrive::kLumaW,
        pixeldrive::kLumaH);

    env->ReleaseByteArrayElements(out_gray36x64, gray_ptr, 0);
    AndroidBitmap_unlockPixels(env, dst_bitmap);
    AndroidBitmap_unlockPixels(env, src_bitmap);
    return JNI_TRUE;
}

JNIEXPORT jfloat JNICALL
Java_com_pixeldrive_agent_nativecore_NativeCore_nativeFrameDiffMae(
    JNIEnv* env,
    jclass /* clazz */,
    jbyteArray prev_arr,
    jbyteArray curr_arr) {
    if (!prev_arr || !curr_arr) return 255.0f;
    const jsize n = env->GetArrayLength(prev_arr);
    if (n <= 0 || env->GetArrayLength(curr_arr) != n) return 255.0f;
    jbyte* prev = env->GetByteArrayElements(prev_arr, nullptr);
    jbyte* curr = env->GetByteArrayElements(curr_arr, nullptr);
    if (!prev || !curr) {
        if (prev) env->ReleaseByteArrayElements(prev_arr, prev, JNI_ABORT);
        if (curr) env->ReleaseByteArrayElements(curr_arr, curr, JNI_ABORT);
        return 255.0f;
    }
    const float mae = pixeldrive::frame_diff_mae(
        reinterpret_cast<const uint8_t*>(prev),
        reinterpret_cast<const uint8_t*>(curr),
        static_cast<size_t>(n));
    env->ReleaseByteArrayElements(curr_arr, curr, JNI_ABORT);
    env->ReleaseByteArrayElements(prev_arr, prev, JNI_ABORT);
    return mae;
}

} // extern "C"
#endif
