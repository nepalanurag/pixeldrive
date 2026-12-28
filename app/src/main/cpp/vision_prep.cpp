#include "pixeldrive_core.h"

#include <algorithm>
#include <climits>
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
#include <android/hardware_buffer.h>
#include <android/hardware_buffer_jni.h>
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
    if (src_w > INT_MAX / 4 || dst_w > INT_MAX / 4) return;
    if (src_stride < src_w * 4 || dst_stride < dst_w * 4) return;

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

    // Precompute horizontal source indices and 8-bit fractional weights in one buffer.
    constexpr int kStackW = 512;
    int stack_table[kStackW * 3];
    std::vector<int> heap_table;
    int* table = stack_table;
    if (dst_w > kStackW) {
        heap_table.resize(static_cast<size_t>(dst_w) * 3u);
        table = heap_table.data();
    }
    int* sx0 = table;
    int* sx1 = table + dst_w;
    int* fx = sx1 + dst_w;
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

float frame_diff_mae_strided_rgba(
    const uint8_t* prev_rgba,
    int prev_stride_bytes,
    const uint8_t* curr_rgba,
    int curr_stride_bytes,
    int width,
    int height) {
    if (!prev_rgba || !curr_rgba || width <= 0 || height <= 0) return 255.0f;
    const int row_bytes = width * 4;
    if (prev_stride_bytes < row_bytes || curr_stride_bytes < row_bytes) return 255.0f;
    uint64_t sum = 0;
    const uint64_t total = static_cast<uint64_t>(row_bytes) * static_cast<uint64_t>(height);
    for (int y = 0; y < height; ++y) {
        const uint8_t* pr = prev_rgba + static_cast<size_t>(y) * static_cast<size_t>(prev_stride_bytes);
        const uint8_t* cr = curr_rgba + static_cast<size_t>(y) * static_cast<size_t>(curr_stride_bytes);
        int i = 0;
#if PD_HAS_NEON
        uint32x4_t acc = vdupq_n_u32(0);
        for (; i + 16 <= row_bytes; i += 16) {
            const uint8x16_t a = vld1q_u8(pr + i);
            const uint8x16_t b = vld1q_u8(cr + i);
            const uint8x16_t diff = vabdq_u8(a, b);
            acc = vpadalq_u16(acc, vpaddlq_u8(diff));
        }
        sum += static_cast<uint64_t>(vaddvq_u32(acc));
#endif
        for (; i < row_bytes; ++i) {
            const int d = static_cast<int>(cr[i]) - static_cast<int>(pr[i]);
            sum += static_cast<uint64_t>(d < 0 ? -d : d);
        }
    }
    return total == 0 ? 0.0f : static_cast<float>(sum) / static_cast<float>(total);
}

void crop_strided_rgba(
    const uint8_t* src_rgba,
    int src_w,
    int src_h,
    int src_stride_bytes,
    int left,
    int top,
    int right,
    int bottom,
    uint8_t* dst_rgba,
    int dst_stride_bytes) {
    if (!src_rgba || !dst_rgba || src_w <= 0 || src_h <= 0) return;
    const int x0 = std::clamp(left, 0, src_w);
    const int y0 = std::clamp(top, 0, src_h);
    const int x1 = std::clamp(right, x0, src_w);
    const int y1 = std::clamp(bottom, y0, src_h);
    const int cw = x1 - x0;
    const int ch = y1 - y0;
    if (cw <= 0 || ch <= 0 || dst_stride_bytes < cw * 4 || src_stride_bytes < src_w * 4) return;
    const size_t copy_bytes = static_cast<size_t>(cw) * 4;
    for (int y = 0; y < ch; ++y) {
        const uint8_t* src_row = src_rgba + static_cast<size_t>(y0 + y) * static_cast<size_t>(src_stride_bytes) +
            static_cast<size_t>(x0) * 4;
        uint8_t* dst_row = dst_rgba + static_cast<size_t>(y) * static_cast<size_t>(dst_stride_bytes);
        std::memcpy(dst_row, src_row, copy_bytes);
    }
}

namespace {

float mean_luma_rect_strided(
    const uint8_t* rgba,
    int stride_bytes,
    int x0,
    int y0,
    int x1,
    int y1) {
    if (x1 <= x0 || y1 <= y0) return 0.0f;
    uint64_t sum = 0;
    uint64_t count = 0;
    for (int y = y0; y < y1; ++y) {
        const uint8_t* row = rgba + static_cast<size_t>(y) * static_cast<size_t>(stride_bytes);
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
        sum += static_cast<uint64_t>(vaddvq_u32(acc));
#endif
        for (; x < x1; ++x) {
            const uint8_t* p = row + x * 4;
            sum += luma_bt601(p[0], p[1], p[2]);
            ++count;
        }
    }
    return count == 0 ? 0.0f : static_cast<float>(sum) / static_cast<float>(count);
}

} // namespace

float switch_luminance_asymmetry(
    const uint8_t* rgba,
    int src_w,
    int src_h,
    int stride_bytes,
    int left,
    int top,
    int right,
    int bottom) {
    if (!rgba || src_w <= 0 || src_h <= 0 || stride_bytes < src_w * 4) return 0.0f;
    const int x0 = std::clamp(left, 0, src_w);
    const int y0 = std::clamp(top, 0, src_h);
    const int x1 = std::clamp(right, x0, src_w);
    const int y1 = std::clamp(bottom, y0, src_h);
    const int rw = x1 - x0;
    const int rh = y1 - y0;
    if (rw < 6 || rh < 4) return 0.0f;
    const int ix = static_cast<int>(rw * 0.15f);
    const int iy = static_cast<int>(rh * 0.15f);
    const int in_x0 = x0 + ix;
    const int in_x1 = x1 - ix;
    const int in_y0 = y0 + iy;
    const int in_y1 = y1 - iy;
    const int in_w = in_x1 - in_x0;
    if (in_w < 3 || in_y1 <= in_y0) return 0.0f;
    const int band_w = std::max(1, static_cast<int>(in_w * 0.35f));
    const float l_left = mean_luma_rect_strided(rgba, stride_bytes, in_x0, in_y0, in_x0 + band_w, in_y1);
    const float l_right = mean_luma_rect_strided(rgba, stride_bytes, in_x1 - band_w, in_y0, in_x1, in_y1);
    return l_right - l_left;
}

bool switch_asymmetry_flipped(float pre_asym, float post_asym, float min_magnitude) {
    return std::fabs(pre_asym) > min_magnitude &&
           std::fabs(post_asym) > min_magnitude &&
           (pre_asym * post_asym < 0.0f);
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

namespace {

struct HardwareBufferLockGuard {
    AHardwareBuffer* buf = nullptr;
    void* addr = nullptr;
    bool locked = false;

    explicit HardwareBufferLockGuard(AHardwareBuffer* b) : buf(b) {
        if (buf && AHardwareBuffer_lock(buf, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &addr) == 0 && addr) {
            locked = true;
        }
    }

    ~HardwareBufferLockGuard() {
        if (locked && buf) {
            AHardwareBuffer_unlock(buf, nullptr);
        }
    }

    HardwareBufferLockGuard(const HardwareBufferLockGuard&) = delete;
    HardwareBufferLockGuard& operator=(const HardwareBufferLockGuard&) = delete;
};

inline bool is_supported_rgba_format(uint32_t fmt) {
    return fmt == AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM || fmt == AHARDWAREBUFFER_FORMAT_R8G8B8X8_UNORM;
}

} // namespace

JNIEXPORT jfloat JNICALL
Java_com_pixeldrive_agent_nativecore_NativeCore_nativeSwitchAsymmetryFromHardwareBuffer(
    JNIEnv* env,
    jclass /* clazz */,
    jobject hw_buffer_obj,
    jint left,
    jint top,
    jint right,
    jint bottom) {
    if (!hw_buffer_obj) return std::nanf("");
    AHardwareBuffer* hb = AHardwareBuffer_fromHardwareBuffer(env, hw_buffer_obj);
    if (!hb) return std::nanf("");
    AHardwareBuffer_Desc desc{};
    AHardwareBuffer_describe(hb, &desc);
    if (!is_supported_rgba_format(desc.format) || desc.width == 0 || desc.height == 0) {
        return std::nanf("");
    }
    HardwareBufferLockGuard guard(hb);
    if (!guard.locked) return std::nanf("");
    const int stride_bytes = static_cast<int>(desc.stride) * 4;
    return pixeldrive::switch_luminance_asymmetry(
        static_cast<const uint8_t*>(guard.addr),
        static_cast<int>(desc.width),
        static_cast<int>(desc.height),
        stride_bytes,
        left,
        top,
        right,
        bottom);
}

JNIEXPORT jint JNICALL
Java_com_pixeldrive_agent_nativecore_NativeCore_nativeCropFromHardwareBuffer(
    JNIEnv* env,
    jclass /* clazz */,
    jobject hw_buffer_obj,
    jintArray rects4_j,
    jobjectArray dst_bitmaps_j) {
    if (!hw_buffer_obj || !rects4_j || !dst_bitmaps_j) return 0;
    const jsize num_dst = env->GetArrayLength(dst_bitmaps_j);
    const jsize rect_len = env->GetArrayLength(rects4_j);
    const int count = std::min(static_cast<int>(num_dst), static_cast<int>(rect_len / 4));
    if (count <= 0) return 0;

    AHardwareBuffer* hb = AHardwareBuffer_fromHardwareBuffer(env, hw_buffer_obj);
    if (!hb) return 0;
    AHardwareBuffer_Desc desc{};
    AHardwareBuffer_describe(hb, &desc);
    if (!is_supported_rgba_format(desc.format) || desc.width == 0 || desc.height == 0) return 0;

    HardwareBufferLockGuard guard(hb);
    if (!guard.locked) return 0;
    jint* rects = env->GetIntArrayElements(rects4_j, nullptr);
    if (!rects) return 0;
    const int src_stride = static_cast<int>(desc.stride) * 4;
    int cropped = 0;
    for (int i = 0; i < count; ++i) {
        jobject bmp = env->GetObjectArrayElement(dst_bitmaps_j, i);
        if (!bmp) continue;
        AndroidBitmapInfo info{};
        if (AndroidBitmap_getInfo(env, bmp, &info) == ANDROID_BITMAP_RESULT_SUCCESS &&
            info.format == ANDROID_BITMAP_FORMAT_RGBA_8888) {
            void* dst_px = nullptr;
            if (AndroidBitmap_lockPixels(env, bmp, &dst_px) == ANDROID_BITMAP_RESULT_SUCCESS && dst_px) {
                pixeldrive::crop_strided_rgba(
                    static_cast<const uint8_t*>(guard.addr),
                    static_cast<int>(desc.width),
                    static_cast<int>(desc.height),
                    src_stride,
                    rects[i * 4 + 0],
                    rects[i * 4 + 1],
                    rects[i * 4 + 2],
                    rects[i * 4 + 3],
                    static_cast<uint8_t*>(dst_px),
                    static_cast<int>(info.stride));
                AndroidBitmap_unlockPixels(env, bmp);
                ++cropped;
            }
        }
        env->DeleteLocalRef(bmp);
    }
    env->ReleaseIntArrayElements(rects4_j, rects, JNI_ABORT);
    return cropped;
}

JNIEXPORT jboolean JNICALL
Java_com_pixeldrive_agent_nativecore_NativeCore_nativeSwitchAsymmetryFlipped(
    JNIEnv* /* env */,
    jclass /* clazz */,
    jfloat pre_asym,
    jfloat post_asym,
    jfloat min_magnitude) {
    return pixeldrive::switch_asymmetry_flipped(pre_asym, post_asym, min_magnitude) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jfloat JNICALL
Java_com_pixeldrive_agent_nativecore_NativeCore_nativeStridedRgbaMae(
    JNIEnv* env,
    jclass /* clazz */,
    jbyteArray prev_arr,
    jint prev_stride,
    jbyteArray curr_arr,
    jint curr_stride,
    jint width,
    jint height) {
    if (!prev_arr || !curr_arr || width <= 0 || height <= 0) return 255.0f;
    jbyte* prev = env->GetByteArrayElements(prev_arr, nullptr);
    jbyte* curr = env->GetByteArrayElements(curr_arr, nullptr);
    if (!prev || !curr) {
        if (prev) env->ReleaseByteArrayElements(prev_arr, prev, JNI_ABORT);
        if (curr) env->ReleaseByteArrayElements(curr_arr, curr, JNI_ABORT);
        return 255.0f;
    }
    const float mae = pixeldrive::frame_diff_mae_strided_rgba(
        reinterpret_cast<const uint8_t*>(prev),
        prev_stride,
        reinterpret_cast<const uint8_t*>(curr),
        curr_stride,
        width,
        height);
    env->ReleaseByteArrayElements(curr_arr, curr, JNI_ABORT);
    env->ReleaseByteArrayElements(prev_arr, prev, JNI_ABORT);
    return mae;
}

} // extern "C"
#endif
