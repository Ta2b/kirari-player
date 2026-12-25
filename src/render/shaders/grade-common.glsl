// What the two shaders of the HDR grade share (grade-table.glsl, grade-pass.glsl): ST 2084 on nits, and the
// luminance and brightest channel of a BT.2020 light.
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
