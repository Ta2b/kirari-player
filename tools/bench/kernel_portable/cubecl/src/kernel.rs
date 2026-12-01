//! Convolution HWC 3×3 C64 de SPAN. Les quatre sous-groupes d'un bloc se
//! partagent les canaux de sortie et lisent la même bande avec son halo.
use cubecl::prelude::*;
use half::f16;

#[cube(launch)]
pub fn convolution(
    image: &[f16],
    weights: &[f16],
    bias: &[f32],
    output: &mut [f16],
    width: u32,
    height: u32,
    #[comptime] m: usize,
    #[comptime] n: usize,
    #[comptime] k: usize,
) {
    let pitch = 64usize;
    let row = CUBE_POS_Y as i32;
    let x0 = CUBE_POS_X as usize * m;
    let plane = PLANE_POS as usize;
    let channel = CUBE_POS_Z as usize * 4 * n + plane * n;
    let len = (m + 2) * 3 * pitch;
    let mut halo = Shared::<[f16]>::new_slice(len);
    let mut results = Shared::<[f16]>::new_slice(m * 4 * n);
    let mut i = UNIT_POS as usize;
    while i < len {
        let p = i / pitch;
        let x = x0 as i32 + (p % (m + 2)) as i32 - 1;
        let y = row + (p / (m + 2)) as i32 - 1;
        let mut v = f16::from_int(0);
        if x >= 0 && x < width as i32 && y >= 0 && y < height as i32 {
            v = image[(y as usize * width as usize + x as usize) * 64 + i % pitch];
        }
        halo[i] = v;
        i += CUBE_DIM as usize;
    }
    sync_cube();
    let acc = cmma::Matrix::<f16>::from_value(
        cmma::MatrixIdent::Accumulator,
        m,
        n,
        k,
        cmma::MatrixLayout::Undefined,
        f16::from_int(0),
    );
    for tap in 0..9usize {
        #[unroll]
        for j in 0..(64 / k) {
            let start = ((tap / 3) * (m + 2) + tap % 3) * pitch + j * k;
            let source = &halo[start..len];
            let a = cmma::Matrix::<f16>::from_slice(
                cmma::MatrixIdent::A,
                m,
                n,
                k,
                cmma::MatrixLayout::RowMajor,
                source,
                pitch as u32,
            );
            let filter = &weights[(channel * 9 + tap) * 64 + j * k..weights.len()];
            let b = cmma::Matrix::<f16>::from_slice(
                cmma::MatrixIdent::B,
                m,
                n,
                k,
                cmma::MatrixLayout::ColMajor,
                filter,
                576,
            );
            cmma::execute(&a, &b, &acc, &acc);
        }
    }
    cmma::store(
        &mut results[plane * n..m * 4 * n],
        &acc,
        (4 * n) as u32,
        cmma::MatrixLayout::RowMajor,
    );
    sync_cube();
    let mut i = UNIT_POS as usize;
    while i < m * 4 * n {
        let x = x0 + i / (4 * n);
        if x < width as usize {
            let c = CUBE_POS_Z as usize * 4 * n + i % (4 * n);
            let v = f32::cast_from(results[i]);
            let bounded = if v != v {
                0.0f32
            } else {
                clamp(v, -65504.0f32, 65504.0f32)
            };
            output[(row as usize * width as usize + x) * 64 + c] =
                f16::cast_from(clamp(bounded + bias[c], 0.0f32, 65504.0f32));
        }
        i += CUBE_DIM as usize;
    }
}
