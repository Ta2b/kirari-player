// What the two shaders of the HDR grade share (grade-table.glsl, grade-pass.glsl): ST 2084 on nits, the
// luminance and brightest channel of a BT.2020 light, its Oklab cone responses, and the axis of the table.
const vec3 KG_LUMA = vec3(0.2627, 0.6780, 0.0593);

vec3 kg_nits(vec3 code) {
    vec3 p = pow(clamp(code, 0.0, 1.0), vec3(1.0 / 78.84375));
    return 10000.0 * pow(max(p - 0.8359375, 0.0) / max(18.8515625 - 18.6875 * p, 1e-6), vec3(6.27739463));
}
vec3 kg_code(vec3 nits) {
    vec3 q = pow(clamp(nits / 10000.0, 0.0, 1.0), vec3(0.1593017578125));
    return pow((0.8359375 + 18.8515625 * q) / (1.0 + 18.6875 * q), vec3(78.84375));
}
float kg_max(vec3 c) {
    return max(c.r, max(c.g, c.b));
}

// To and from the cone responses of Oklab, on row vectors.
const mat3 KG_RGB_TO_LMS = mat3(0.6166884418, 0.3601590705, 0.0230432935,
                                0.2651401962, 0.6358564847, 0.0990302336,
                                0.1001506451, 0.2040043234, 0.6963246774);
const mat3 KG_LMS_TO_RGB = mat3(2.1401404110, -1.2463559505, 0.1064317259,
                                -0.8848324528, 2.1631727207, -0.2783615921,
                                -0.0485790580, -0.4544909080, 1.5023562946);

#if KG_AXIS
// The nodes of the table are where a polynomial of the logarithm puts them (render/grade_axis.h).
vec3 kg_node(vec3 n) {
    vec3 l = log2(max(n, 0.0) + kg_axis_shift);
    return kg_axis_low.x + l * (kg_axis_low.y + l * (kg_axis_low.z + l * (kg_axis_high.x + l * kg_axis_high.y)));
}
#endif
