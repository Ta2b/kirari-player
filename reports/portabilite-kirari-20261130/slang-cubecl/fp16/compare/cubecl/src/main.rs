//! CubeCL CMMA 16³, RIFE C16 : mêmes vues HWC, halo 16×8 et poids K-major que Slang/GLSL.
//! Le CPU ne réalise que l'oracle externe/les contrôles ; aucun runtime autre que Vulkan SPIR-V.
use cubecl::future::block_on;
use cubecl::ir::{ElemType, FloatKind, features::MmaConfig};
use cubecl::prelude::*;
use cubecl::profile::TimingMethod;
use cubecl::server::Handle;
use cubecl_runtime::runtime::Runtime;
use cubecl_wgpu::{SpirvCompiler, WgpuBackend, WgpuDevice, WgpuDeviceKind, WgpuRuntime};
use half::f16;
use std::{env, fs, path::Path};

#[cube]
fn rife_round(v: f32) -> f16 {
    let mut bounded = v;
    if bounded < -65504.0f32 { bounded = -65504.0f32; }
    if bounded > 65504.0f32 { bounded = 65504.0f32; }
    let h = f16::cast_from(bounded);
    let back = f32::cast_from(h);
    if back < 0.0f32 { f16::cast_from(back * 0.2f32) } else { h }
}

#[cube(launch)]
fn conv_cmma_halo(x: &[f16], w: &[f16], b: &[f32], shape: &[u32], y: &mut [f16]) {
    let width = shape[0] as usize;
    let height = shape[1] as usize;
    let gx = CUBE_POS_X as usize;
    let gy = CUBE_POS_Y as usize;
    let sg = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    // 18×10 pixels ×16 canaux = fenêtre 16×8 et halo 1, partagée par 4 plans de 32.
    let mut halo = Shared::<[f16]>::new_aligned_slice(2880usize, 16usize);
    let mut result = Shared::<[f32]>::new_aligned_slice(1024usize, 16usize);
    let mut i = UNIT_POS as usize;
    while i < 2880usize {
        let p = i / 16usize;
        let sx = (gx * 16usize + p % 18usize) as i32 - 1;
        let sy = (gy * 8usize + p / 18usize) as i32 - 1;
        let mut v = f16::cast_from(0.0f32);
        if sx >= 0 && sy >= 0 && sx < width as i32 && sy < height as i32 {
            v = x[(sy as usize * width + sx as usize) * 16usize + i % 16usize];
        }
        halo[i] = v;
        i += 128usize;
    }
    sync_cube();
    // Deux tuiles M16 N16 de lignes horizontales par plan ; K=16 et un seul paquet C16.
    let c0 = cmma::Matrix::<f32>::from_value(cmma::MatrixIdent::Accumulator,16usize,16usize,16usize,
        cmma::MatrixLayout::Undefined,0.0f32);
    let c1 = cmma::Matrix::<f32>::from_value(cmma::MatrixIdent::Accumulator,16usize,16usize,16usize,
        cmma::MatrixLayout::Undefined,0.0f32);
    for tap in 0usize..9usize {
        let ky = tap / 3usize;
        let kx = tap % 3usize;
        let a0_at = ((sg*2usize+ky)*18usize+kx)*16usize;
        let a1_at = a0_at+18usize*16usize;
        let b_at = tap*256usize;
        let a0 = cmma::Matrix::<f16>::from_slice(cmma::MatrixIdent::A,16usize,16usize,16usize,
            cmma::MatrixLayout::RowMajor,&halo[a0_at..a0_at+256usize],16);
        let a1 = cmma::Matrix::<f16>::from_slice(cmma::MatrixIdent::A,16usize,16usize,16usize,
            cmma::MatrixLayout::RowMajor,&halo[a1_at..a1_at+256usize],16);
        let mat_b = cmma::Matrix::<f16>::from_slice(cmma::MatrixIdent::B,16usize,16usize,16usize,
            cmma::MatrixLayout::RowMajor,&w[b_at..b_at+256usize],16);
        cmma::execute(&a0,&mat_b,&c0,&c0);
        cmma::execute(&a1,&mat_b,&c1,&c1);
    }
    let start = sg * 256usize;
    cmma::store(&mut result[start..start+256usize],&c0,16,cmma::MatrixLayout::RowMajor);
    sync_cube();
    let mut j=lane;
    while j<256usize {
        let px=gx*16usize+j/16usize;let py=gy*8usize+sg*2usize;let co=j%16usize;
        if px<width && py<height { y[(py*width+px)*16usize+co]=rife_round(result[start+j]+b[co]); }
        j+=32usize;
    }
    sync_cube();
    cmma::store(&mut result[start..start+256usize],&c1,16,cmma::MatrixLayout::RowMajor);
    sync_cube();
    let mut j=lane;
    while j<256usize {
        let px=gx*16usize+j/16usize;let py=gy*8usize+sg*2usize+1usize;let co=j%16usize;
        if px<width && py<height { y[(py*width+px)*16usize+co]=rife_round(result[start+j]+b[co]); }
        j+=32usize;
    }
}

fn launch(client:&Client,x:&Handle,w:&Handle,b:&Handle,shape:&Handle,y:&Handle,width:u32,height:u32) {
    let count=width as usize*height as usize*16;
    unsafe {
        conv_cmma_halo::launch(client,CubeCount::Static(width.div_ceil(16),height.div_ceil(8),1),CubeDim::new_1d(128),
          BufferArg::from_raw_parts(x.clone(),count),BufferArg::from_raw_parts(w.clone(),16*9*16),
          BufferArg::from_raw_parts(b.clone(),16),BufferArg::from_raw_parts(shape.clone(),2),BufferArg::from_raw_parts(y.clone(),count));
    }
}
fn verify(actual:&[u8],reference:&[u8]) {
    assert_eq!(actual.len(),reference.len());
    let diff=actual.chunks_exact(2).zip(reference.chunks_exact(2)).filter(|(a,b)|a!=b).count();
    println!("exact\t{}\tbad_codes\t{diff}",actual.len()/2);assert_eq!(diff,0,"sortie FP16 hors oracle exact");
}
fn main() {
    let args:Vec<String>=env::args().collect();
    if args.len()==2&&args[1]=="--help" { println!("cubecl_cmma_rife FIXTURE OUTPUT W H REPS(0=qualité)");return; }
    assert_eq!(args.len(),6);
    let folder=Path::new(&args[1]);let output=Path::new(&args[2]);assert!(!output.exists());
    let width:u32=args[3].parse().unwrap();let height:u32=args[4].parse().unwrap();let reps:usize=args[5].parse().unwrap();
    assert!(matches!((width,height),(17,13)|(960,540))&&reps<=16);
    let count=width as usize*height as usize*16;
    let x=fs::read(folder.join("x.f16")).unwrap();let w=fs::read(folder.join("packed.f16")).unwrap();
    let b=fs::read(folder.join("bias.f32")).unwrap();let reference=fs::read(folder.join("rife.ref.f16")).unwrap();
    assert_eq!((x.len(),w.len(),b.len(),reference.len()),(count*2,16*9*16*2,16*4,count*2));
    let device=WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(0)).on(WgpuBackend::Vulkan);
    let client=<WgpuRuntime<SpirvCompiler>>::client(&device);let props=client.properties();
    assert!(props.identity.physical.is_some());assert_eq!(props.identity.name,"NVIDIA GeForce RTX 4070 Ti");
    assert_eq!((props.hardware.plane_size_min,props.hardware.plane_size_max),(32,32));
    assert!(client.features().matmul.cmma.contains(&MmaConfig{a_type:ElemType::Float(FloatKind::F16),
      b_type:ElemType::Float(FloatKind::F16),cd_type:ElemType::Float(FloatKind::F32),m:16,k:16,n:16}),"CMMA 16³ f16/f32 non disponible");
    if reps>0 { assert_eq!(props.timing_method,TimingMethod::Device); }
    println!("device\t{}\truntime\t{}\tfingerprint\t{}\tCMMA 16³ F16,F16,F32\tplane32",props.identity.name,client.name(),props.identity.fingerprint);
    let input=client.create_from_slice(&x);let weights=client.create_from_slice(&w);let bias=client.create_from_slice(&b);
    let shape=client.create_from_slice(&[width.to_le_bytes(),height.to_le_bytes()].concat());
    let poison:Vec<u8>=(0..count).flat_map(|_|0x7e00u16.to_le_bytes()).collect();let out=client.create_from_slice(&poison);
    let run=||launch(&client,&input,&weights,&bias,&shape,&out,width,height);
    run();let first=client.read_one_unchecked(out.clone());verify(&first,&reference);
    if reps>0 {for pass in 1..=2 {
      for _ in 0..4 { run(); }block_on(client.sync()).unwrap();
      let mut samples=Vec::with_capacity(reps);
      for _ in 0..reps {let token=client.profile_start().unwrap();run();let d=client.profile_end(token).unwrap();assert_eq!(d.timing_method(),TimingMethod::Device);samples.push(d);}
      block_on(client.sync()).unwrap();for sample in samples {let t=block_on(sample.resolve()).unwrap();println!("gpu_us_{pass}\t{:.6}",t.duration().as_secs_f64()*1e6);}
    }}
    let last=client.read_one_unchecked(out);verify(&last,&reference);assert_eq!(&*first,&*last);
    assert_eq!(&*client.read_one_unchecked(input),&x[..]);fs::write(output,&*last).unwrap();
}
