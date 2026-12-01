// Generated from ONNX "/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/reports/portabilite-kirari-20261130/iree-burn/burn-probe/models/rife.onnx" by burn-onnx
extern crate alloc;
use burn::prelude::*;
use burn::nn::PaddingConfig2d;
use burn::nn::conv::Conv2d;
use burn::nn::conv::Conv2dConfig;
use burn::nn::conv::ConvTranspose2d;
use burn::nn::conv::ConvTranspose2dConfig;
use burn::tensor::Bytes;
use burn_store::BurnpackStore;
use burn_store::ModuleSnapshot;


#[derive(Module, Debug)]
pub struct Model {
    constant5: burn::module::Param<Tensor<4>>,
    constant8: burn::module::Param<Tensor<4>>,
    constant11: burn::module::Param<Tensor<4>>,
    constant14: burn::module::Param<Tensor<4>>,
    constant17: burn::module::Param<Tensor<4>>,
    constant20: burn::module::Param<Tensor<4>>,
    constant23: burn::module::Param<Tensor<4>>,
    constant26: burn::module::Param<Tensor<4>>,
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
    convtranspose2d1: ConvTranspose2d,
    #[module(skip)]
    device: Device,
}


extern crate std;

impl Default for Model {
    fn default() -> Self {
        Self::from_file(
            "/dev/shm/kirari-burn-SgNWiz/target/debug/build/kirari-burn-probe-1c2a6e137683cd39/out/model/rife.bpk",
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
            >::zeros([1, 32, 1, 1], (device, burn::tensor::DType::F16)),
            device.clone(),
            false,
            [1, 32, 1, 1].into(),
        );
        let constant8: burn::module::Param<Tensor<4>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                4,
            >::zeros([1, 32, 1, 1], (device, burn::tensor::DType::F16)),
            device.clone(),
            false,
            [1, 32, 1, 1].into(),
        );
        let constant11: burn::module::Param<Tensor<4>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                4,
            >::zeros([1, 32, 1, 1], (device, burn::tensor::DType::F16)),
            device.clone(),
            false,
            [1, 32, 1, 1].into(),
        );
        let constant14: burn::module::Param<Tensor<4>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                4,
            >::zeros([1, 32, 1, 1], (device, burn::tensor::DType::F16)),
            device.clone(),
            false,
            [1, 32, 1, 1].into(),
        );
        let constant17: burn::module::Param<Tensor<4>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                4,
            >::zeros([1, 32, 1, 1], (device, burn::tensor::DType::F16)),
            device.clone(),
            false,
            [1, 32, 1, 1].into(),
        );
        let constant20: burn::module::Param<Tensor<4>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                4,
            >::zeros([1, 32, 1, 1], (device, burn::tensor::DType::F16)),
            device.clone(),
            false,
            [1, 32, 1, 1].into(),
        );
        let constant23: burn::module::Param<Tensor<4>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                4,
            >::zeros([1, 32, 1, 1], (device, burn::tensor::DType::F16)),
            device.clone(),
            false,
            [1, 32, 1, 1].into(),
        );
        let constant26: burn::module::Param<Tensor<4>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| Tensor::<
                4,
            >::zeros([1, 32, 1, 1], (device, burn::tensor::DType::F16)),
            device.clone(),
            false,
            [1, 32, 1, 1].into(),
        );
        let conv2d1 = Conv2dConfig::new([28, 16], [3, 3])
            .with_stride([2, 2])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv2d2 = Conv2dConfig::new([16, 32], [3, 3])
            .with_stride([2, 2])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv2d3 = Conv2dConfig::new([32, 32], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv2d4 = Conv2dConfig::new([32, 32], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv2d5 = Conv2dConfig::new([32, 32], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv2d6 = Conv2dConfig::new([32, 32], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv2d7 = Conv2dConfig::new([32, 32], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv2d8 = Conv2dConfig::new([32, 32], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv2d9 = Conv2dConfig::new([32, 32], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let conv2d10 = Conv2dConfig::new([32, 32], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(true)
            .init(device);
        let convtranspose2d1 = ConvTranspose2dConfig::new([32, 52], [4, 4])
            .with_stride([2, 2])
            .with_padding([1, 1])
            .with_padding_out([0, 0])
            .with_dilation([1, 1])
            .with_groups(1)
            .with_bias(true)
            .init(device);
        Self {
            constant5,
            constant8,
            constant11,
            constant14,
            constant17,
            constant20,
            constant23,
            constant26,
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
            convtranspose2d1,
            device: device.clone(),
        }
    }

    #[allow(clippy::let_and_return, clippy::approx_constant)]
    pub fn forward(&self, concat_5_output_0: Tensor<4>) -> Tensor<4> {
        let constant5_out1 = self.constant5.val();
        let constant8_out1 = self.constant8.val();
        let constant11_out1 = self.constant11.val();
        let constant14_out1 = self.constant14.val();
        let constant17_out1 = self.constant17.val();
        let constant20_out1 = self.constant20.val();
        let constant23_out1 = self.constant23.val();
        let constant26_out1 = self.constant26.val();
        let conv2d1_out1 = self.conv2d1.forward(concat_5_output_0);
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
        let mul1_out1 = conv2d3_out1.mul(constant5_out1);
        let add1_out1 = mul1_out1.add(leakyrelu2_out1);
        let leakyrelu3_out1 = burn::tensor::activation::leaky_relu(
            add1_out1,
            0.20000000298023224,
        );
        let conv2d4_out1 = self.conv2d4.forward(leakyrelu3_out1.clone());
        let mul2_out1 = conv2d4_out1.mul(constant8_out1);
        let add2_out1 = mul2_out1.add(leakyrelu3_out1);
        let leakyrelu4_out1 = burn::tensor::activation::leaky_relu(
            add2_out1,
            0.20000000298023224,
        );
        let conv2d5_out1 = self.conv2d5.forward(leakyrelu4_out1.clone());
        let mul3_out1 = conv2d5_out1.mul(constant11_out1);
        let add3_out1 = mul3_out1.add(leakyrelu4_out1);
        let leakyrelu5_out1 = burn::tensor::activation::leaky_relu(
            add3_out1,
            0.20000000298023224,
        );
        let conv2d6_out1 = self.conv2d6.forward(leakyrelu5_out1.clone());
        let mul4_out1 = conv2d6_out1.mul(constant14_out1);
        let add4_out1 = mul4_out1.add(leakyrelu5_out1);
        let leakyrelu6_out1 = burn::tensor::activation::leaky_relu(
            add4_out1,
            0.20000000298023224,
        );
        let conv2d7_out1 = self.conv2d7.forward(leakyrelu6_out1.clone());
        let mul5_out1 = conv2d7_out1.mul(constant17_out1);
        let add5_out1 = mul5_out1.add(leakyrelu6_out1);
        let leakyrelu7_out1 = burn::tensor::activation::leaky_relu(
            add5_out1,
            0.20000000298023224,
        );
        let conv2d8_out1 = self.conv2d8.forward(leakyrelu7_out1.clone());
        let mul6_out1 = conv2d8_out1.mul(constant20_out1);
        let add6_out1 = mul6_out1.add(leakyrelu7_out1);
        let leakyrelu8_out1 = burn::tensor::activation::leaky_relu(
            add6_out1,
            0.20000000298023224,
        );
        let conv2d9_out1 = self.conv2d9.forward(leakyrelu8_out1.clone());
        let mul7_out1 = conv2d9_out1.mul(constant23_out1);
        let add7_out1 = mul7_out1.add(leakyrelu8_out1);
        let leakyrelu9_out1 = burn::tensor::activation::leaky_relu(
            add7_out1,
            0.20000000298023224,
        );
        let conv2d10_out1 = self.conv2d10.forward(leakyrelu9_out1.clone());
        let mul8_out1 = conv2d10_out1.mul(constant26_out1);
        let add8_out1 = mul8_out1.add(leakyrelu9_out1);
        let leakyrelu10_out1 = burn::tensor::activation::leaky_relu(
            add8_out1,
            0.20000000298023224,
        );
        let convtranspose2d1_out1 = self.convtranspose2d1.forward(leakyrelu10_out1);
        convtranspose2d1_out1
    }
}
