// Generated from ONNX "/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/reports/portabilite-kirari-20261130/iree-burn/burn-probe/models/temporalfix.onnx" by burn-onnx
extern crate alloc;
use burn::prelude::*;
use burn::nn::PaddingConfig2d;
use burn::nn::conv::Conv2d;
use burn::nn::conv::Conv2dConfig;
use burn::tensor::Bytes;
use burn_store::BurnpackStore;
use burn_store::ModuleSnapshot;


#[derive(Module, Debug)]
pub struct Model {
    constant5: burn::module::Param<Tensor<4>>,
    constant10: burn::module::Param<Tensor<4>>,
    constant15: burn::module::Param<Tensor<4>>,
    constant20: burn::module::Param<Tensor<4>>,
    conv2d1: Conv2d,
    conv2d2: Conv2d,
    conv2d3: Conv2d,
    conv2d4: Conv2d,
    conv2d5: Conv2d,
    conv2d6: Conv2d,
    conv2d7: Conv2d,
    conv2d8: Conv2d,
    conv2d9: Conv2d,
    conv2d10: Conv2d,
    conv2d11: Conv2d,
    #[module(skip)]
    device: Device,
}


extern crate std;

impl Default for Model {
    fn default() -> Self {
        Self::from_file(
            "/dev/shm/kirari-burn-SgNWiz/target/debug/build/kirari-burn-probe-1c2a6e137683cd39/out/model/temporalfix.bpk",
            &Default::default(),
        )
    }
}

impl Model {
    /// Load model weights from a burnpack file.
    pub fn from_file<P: AsRef<std::path::Path>>(file: P, device: &Device) -> Self {
        let mut model = Self::new(device);
        let mut store = BurnpackStore::from_file(&file);
        model
            .load_from(&mut store)
            .unwrap_or_else(|e| {
                panic!("Failed to load burnpack file {}: {e}", file.as_ref().display())
            });
        model
    }

    /// Load model weights from in-memory bytes.
    ///
    /// The bytes must be the contents of a `.bpk` file.
    pub fn from_bytes(bytes: Bytes, device: &Device) -> Self {
        let mut model = Self::new(device);
        let mut store = BurnpackStore::from_bytes(Some(bytes));
        model
            .load_from(&mut store)
            .unwrap_or_else(|e| panic!("Failed to load burnpack bytes: {e}"));
        model
    }
}

impl Model {
    #[allow(unused_variables)]
    pub fn new(device: &Device) -> Self {
        let constant5: burn::module::Param<Tensor<4>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                4,
            >::zeros([1, 48, 1, 1], (device, burn::tensor::DType::F16)),
            device.clone(),
            false,
            [1, 48, 1, 1].into(),
        );
        let constant10: burn::module::Param<Tensor<4>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                4,
            >::zeros([1, 48, 1, 1], (device, burn::tensor::DType::F16)),
            device.clone(),
            false,
            [1, 48, 1, 1].into(),
        );
        let constant15: burn::module::Param<Tensor<4>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                4,
            >::zeros([1, 48, 1, 1], (device, burn::tensor::DType::F16)),
            device.clone(),
            false,
            [1, 48, 1, 1].into(),
        );
        let constant20: burn::module::Param<Tensor<4>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                4,
            >::zeros([1, 48, 1, 1], (device, burn::tensor::DType::F16)),
            device.clone(),
            false,
            [1, 48, 1, 1].into(),
        );
        let conv2d1 = Conv2dConfig::new([26, 24], [3, 3])
            .with_stride([2, 2])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv2d2 = Conv2dConfig::new([24, 48], [3, 3])
            .with_stride([2, 2])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv2d3 = Conv2dConfig::new([48, 48], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(48)
            .with_bias(true)
            .init(device);
        let conv2d4 = Conv2dConfig::new([48, 48], [1, 1])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Valid)
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv2d5 = Conv2dConfig::new([48, 48], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(48)
            .with_bias(true)
            .init(device);
        let conv2d6 = Conv2dConfig::new([48, 48], [1, 1])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Valid)
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv2d7 = Conv2dConfig::new([48, 48], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(48)
            .with_bias(true)
            .init(device);
        let conv2d8 = Conv2dConfig::new([48, 48], [1, 1])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Valid)
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv2d9 = Conv2dConfig::new([48, 48], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(48)
            .with_bias(true)
            .init(device);
        let conv2d10 = Conv2dConfig::new([48, 48], [1, 1])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Valid)
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv2d11 = Conv2dConfig::new([48, 11], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(true)
            .init(device);
        Self {
            constant5,
            constant10,
            constant15,
            constant20,
            conv2d1,
            conv2d2,
            conv2d3,
            conv2d4,
            conv2d5,
            conv2d6,
            conv2d7,
            conv2d8,
            conv2d9,
            conv2d10,
            conv2d11,
            device: device.clone(),
        }
    }

    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(&self, aligner_blocks_2_concat_output_0: Tensor<4>) -> Tensor<4> {
        let constant5_out1 = self.constant5.val();
        let constant10_out1 = self.constant10.val();
        let constant15_out1 = self.constant15.val();
        let constant20_out1 = self.constant20.val();
        let conv2d1_out1 = self.conv2d1.forward(aligner_blocks_2_concat_output_0);
        let leakyrelu1_out1 = burn::tensor::activation::leaky_relu(
            conv2d1_out1,
            0.20000000298023224,
        );
        let conv2d2_out1 = self.conv2d2.forward(leakyrelu1_out1);
        let leakyrelu2_out1 = burn::tensor::activation::leaky_relu(
            conv2d2_out1,
            0.20000000298023224,
        );
        let conv2d3_out1 = self.conv2d3.forward(leakyrelu2_out1.clone());
        let conv2d4_out1 = self.conv2d4.forward(conv2d3_out1);
        let mul1_out1 = conv2d4_out1.mul(constant5_out1);
        let add1_out1 = mul1_out1.add(leakyrelu2_out1);
        let leakyrelu3_out1 = burn::tensor::activation::leaky_relu(
            add1_out1,
            0.20000000298023224,
        );
        let conv2d5_out1 = self.conv2d5.forward(leakyrelu3_out1.clone());
        let conv2d6_out1 = self.conv2d6.forward(conv2d5_out1);
        let mul2_out1 = conv2d6_out1.mul(constant10_out1);
        let add2_out1 = mul2_out1.add(leakyrelu3_out1);
        let leakyrelu4_out1 = burn::tensor::activation::leaky_relu(
            add2_out1,
            0.20000000298023224,
        );
        let conv2d7_out1 = self.conv2d7.forward(leakyrelu4_out1.clone());
        let conv2d8_out1 = self.conv2d8.forward(conv2d7_out1);
        let mul3_out1 = conv2d8_out1.mul(constant15_out1);
        let add3_out1 = mul3_out1.add(leakyrelu4_out1);
        let leakyrelu5_out1 = burn::tensor::activation::leaky_relu(
            add3_out1,
            0.20000000298023224,
        );
        let conv2d9_out1 = self.conv2d9.forward(leakyrelu5_out1.clone());
        let conv2d10_out1 = self.conv2d10.forward(conv2d9_out1);
        let mul4_out1 = conv2d10_out1.mul(constant20_out1);
        let add4_out1 = mul4_out1.add(leakyrelu5_out1);
        let leakyrelu6_out1 = burn::tensor::activation::leaky_relu(
            add4_out1,
            0.20000000298023224,
        );
        let conv2d11_out1 = self.conv2d11.forward(leakyrelu6_out1);
        conv2d11_out1
    }
}
