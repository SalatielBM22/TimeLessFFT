// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22
// Derived and reimplemented from ZL-Audio/zldsp_fft (Apache-2.0).

//! High-precision first-octant twiddle anchors and Taylor residual coefficients.
//! Ported bit-for-bit from `zldsp_fft_common_twiddle_constants.hpp`.

#[derive(Copy, Clone, Debug)]
pub(crate) struct DoubleDouble {
    pub hi: f64,
    pub lo: f64,
}

impl DoubleDouble {
    #[inline(always)]
    pub(crate) const fn new(hi: f64, lo: f64) -> Self {
        Self { hi, lo }
    }
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct Anchor {
    pub c: DoubleDouble,
    pub s: DoubleDouble,
}

pub(crate) const K_ANCHORS: [Anchor; 129] = [
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x0000000000000000),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fefffd8858e8a92),
            f64::from_bits(0x3c8359c71883bcf7),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3f7921f0fe670071),
            f64::from_bits(0x3bfab967fe6b7a9b),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fefff62169b92db),
            f64::from_bits(0x3c85dda3c81fbd0d),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3f8921d1fcdec784),
            f64::from_bits(0x3c29878ebe836d9d),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feffe9cb44b51a1),
            f64::from_bits(0x3c75b43366df6670),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3f92d936bbe30efd),
            f64::from_bits(0x3c2b5f91ee371d64),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feffd886084cd0d),
            f64::from_bits(0xbc81354d4556e4cb),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3f992155f7a3667e),
            f64::from_bits(0xbbfb1d63091a0130),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feffc251df1d3f8),
            f64::from_bits(0x3c77a7d209f32d43),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3f9f693731d1cf01),
            f64::from_bits(0xbbd3fe9bc66286c7),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feffa72effef75d),
            f64::from_bits(0xbc88b4cdcdb25956),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fa2d865759455cd),
            f64::from_bits(0x3c2686f65ba93ac0),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feff871dadb81df),
            f64::from_bits(0x3c78b1c676208aa4),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fa5fc00d290cd43),
            f64::from_bits(0x3c4a2669a693a8e1),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feff621e3796d7e),
            f64::from_bits(0xbc6c57bc2e24aa15),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fa91f65f10dd814),
            f64::from_bits(0xbc2912bd0d569a90),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feff3830f8d575c),
            f64::from_bits(0xbc795e1e79d335f7),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fac428d12c0d7e3),
            f64::from_bits(0xbc389bc74b58c513),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feff095658e71ad),
            f64::from_bits(0x3c801a8ce18a4b9e),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3faf656e79f820e0),
            f64::from_bits(0xbc22e1ebe392bffe),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fefed58ecb673c4),
            f64::from_bits(0xbc7e6e462a7ae686),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fb1440134d709b3),
            f64::from_bits(0xbc5fec446daea6ad),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fefe9cdad01883a),
            f64::from_bits(0x3c6521ecd0c67e35),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fb2d52092ce19f6),
            f64::from_bits(0xbc49a088a8bf6b2c),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fefe5f3af2e3940),
            f64::from_bits(0x3c8b213f18c9cf17),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fb4661179272096),
            f64::from_bits(0xbc54b109f2406c4c),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fefe1cafcbd5b09),
            f64::from_bits(0x3c6a23e3202a884e),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fb5f6d00a9aa419),
            f64::from_bits(0xbc4f4022d03f6c9a),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fefdd539ff1f456),
            f64::from_bits(0xbc7ab13cbbec1781),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fb787586a5d5b21),
            f64::from_bits(0x3c55f7589f083399),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fefd88da3d12526),
            f64::from_bits(0xbc887df6378811c7),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fb917a6bc29b42c),
            f64::from_bits(0xbc3e2718d26ed688),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fefd37914220b84),
            f64::from_bits(0x3c852e9d7b772791),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fbaa7b724495c03),
            f64::from_bits(0x3c5e5399ba0967b8),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fefce15fd6da67b),
            f64::from_bits(0xbc75dd6f830d4c09),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fbc3785c79ec2d5),
            f64::from_bits(0xbc24f39df133fb21),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fefc8646cfeb721),
            f64::from_bits(0x3c83143dc43a9b9d),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fbdc70ecbae9fc9),
            f64::from_bits(0x3c32fda2d73295ee),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fefc26470e19fd3),
            f64::from_bits(0x3c81ec8668ecacee),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fbf564e56a9730e),
            f64::from_bits(0x3c4a2704729ae56d),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fefbc1617e44186),
            f64::from_bits(0xbc458ec496dc4ecb),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fc072a047ba831d),
            f64::from_bits(0x3c519db1f70118ca),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fefb5797195d741),
            f64::from_bits(0x3c71bfac7397cc08),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fc139f0cedaf577),
            f64::from_bits(0xbc6523434d1b3cfa),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fefae8e8e46cfbb),
            f64::from_bits(0xbc73a9e414732d97),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fc20116d4ec7bcf),
            f64::from_bits(0xbc6242c8e1053452),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fefa7557f08a517),
            f64::from_bits(0xbc87a0a8ca13571f),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fc2c8106e8e613a),
            f64::from_bits(0x3c513000a89a11e0),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fef9fce55adb2c8),
            f64::from_bits(0x3c7f2a06fab9f9d1),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fc38edbb0cd8d14),
            f64::from_bits(0xbc6198c21fbf7718),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fef97f924c9099b),
            f64::from_bits(0xbc8e2ae0eea5963b),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fc45576b1293e5a),
            f64::from_bits(0xbc5285a24119f7b1),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fef8fd5ffae41db),
            f64::from_bits(0xbc78cfd77fd970d2),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fc51bdf8597c5f2),
            f64::from_bits(0xbc29f9976af04aa5),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fef8764fa714ba9),
            f64::from_bits(0x3c7ab256778ffcb6),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fc5e214448b3fc6),
            f64::from_bits(0x3c6531ff779ddac6),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fef7ea629e63d6e),
            f64::from_bits(0x3c8ba92d57ebfedd),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fc6a81304f64ab2),
            f64::from_bits(0x3c5f0cd73fb5d8d4),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fef7599a3a12077),
            f64::from_bits(0x3c884f31d743195c),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fc76dd9de50bf31),
            f64::from_bits(0x3c61d5eeec501b2f),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fef6c3f7df5bbb7),
            f64::from_bits(0x3c78561ce9d5ef5b),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fc83366e89c64c6),
            f64::from_bits(0xbc6192952df10db8),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fef6297cff75cb0),
            f64::from_bits(0x3c7562172a361fd3),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fc8f8b83c69a60b),
            f64::from_bits(0xbc626d19b9ff8d82),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fef58a2b1789e84),
            f64::from_bits(0x3c71f4a188aa3680),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fc9bdcbf2dc4366),
            f64::from_bits(0x3c69632d189956fe),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fef4e603b0b2f2d),
            f64::from_bits(0xbc78ee01e695ac05),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fca82a025b00451),
            f64::from_bits(0xbc687905ffd084ad),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fef43d085ff92dd),
            f64::from_bits(0xbc88fde71e361c05),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fcb4732ef3d6722),
            f64::from_bits(0x3c6bbe5d5d75cbd8),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fef38f3ac64e589),
            f64::from_bits(0xbc7d7bafb51f72e6),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fcc0b826a7e4f63),
            f64::from_bits(0xbc1af1439e521935),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fef2dc9c9089a9d),
            f64::from_bits(0x3c45407460bdfc07),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fcccf8cb312b286),
            f64::from_bits(0x3c52382b0aecadf8),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fef2252f7763ada),
            f64::from_bits(0xbc820cb81c8d94ab),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fcd934fe5454311),
            f64::from_bits(0x3c675b92277107ad),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fef168f53f7205d),
            f64::from_bits(0xbc626a6c1f015601),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fce56ca1e101a1b),
            f64::from_bits(0x3c646ac3f9fd0227),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fef0a7efb9230d7),
            f64::from_bits(0x3c752c7adc6b4989),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fcf19f97b215f1b),
            f64::from_bits(0xbc642deef11da2c4),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feefe220c0b95ec),
            f64::from_bits(0x3c8c853b7bf7e0cd),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fcfdcdc1adfedf9),
            f64::from_bits(0xbc62dba4580ed7bb),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feef178a3e473c2),
            f64::from_bits(0x3c86310a67fe774f),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd04fb80e37fdae),
            f64::from_bits(0xbc0412cdb72583cc),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feee482e25a9dbc),
            f64::from_bits(0xbc7b6066ef81af2a),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd0b0d9cfdbdb90),
            f64::from_bits(0x3c53b3a7b8d1200d),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feed740e7684963),
            f64::from_bits(0x3c7e82c791f59cc2),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd111d262b1f677),
            f64::from_bits(0x3c7824c20ab7aa9a),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feec9b2d3c3bf84),
            f64::from_bits(0x3c719119d358de05),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd172a0d7765177),
            f64::from_bits(0x3c622575f33366be),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feebbd8c8df0b74),
            f64::from_bits(0x3c7c6c8c615e7277),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd1d3443f4cdb3e),
            f64::from_bits(0xbc6720d41c13519e),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feeadb2e8e7a88e),
            f64::from_bits(0xbc892ec52ea226a3),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd233bbabc3bb71),
            f64::from_bits(0x3c799b04e23259ef),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fee9f4156c62dda),
            f64::from_bits(0x3c8760b1e2e3f81e),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd294062ed59f06),
            f64::from_bits(0xbc75d28da2c4612d),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fee9084361df7f2),
            f64::from_bits(0x3c8cdfc7ce9dc3e9),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd2f422daec0387),
            f64::from_bits(0xbc77501ba473da6f),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fee817bab4cd10d),
            f64::from_bits(0xbc7d0afe686b5e0a),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd35410c2e18152),
            f64::from_bits(0xbc73cb002f96e062),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fee7227db6a9744),
            f64::from_bits(0x3c82128794da5a50),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd3b3cefa0414b7),
            f64::from_bits(0x3c7f36dc4a9c2294),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fee6288ec48e112),
            f64::from_bits(0xbc616b56f2847754),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd4135c94176601),
            f64::from_bits(0x3c70c97c4afa2518),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fee529f04729ffc),
            f64::from_bits(0x3c89075d6e6dfc8b),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd472b8a5571054),
            f64::from_bits(0xbc701ea0fe4dff23),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fee426a4b2bc17e),
            f64::from_bits(0x3c8a873889744882),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd4d1e24278e76a),
            f64::from_bits(0x3c62417218792858),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fee31eae870ce25),
            f64::from_bits(0xbc7bc7094538d678),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd530d880af3c24),
            f64::from_bits(0xbc7fab8e2103fbd6),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fee212104f686e5),
            f64::from_bits(0xbc8014c76c126527),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd58f9a75ab1fdd),
            f64::from_bits(0xbc1efdc0d58cf620),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fee100cca2980ac),
            f64::from_bits(0xbc602d182acdf825),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd5ee27379ea693),
            f64::from_bits(0x3c7634ff2fa75245),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fedfeae622dbe2b),
            f64::from_bits(0xbc8514ea88425567),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd64c7ddd3f27c6),
            f64::from_bits(0x3c510d2b4a664121),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feded05f7de47da),
            f64::from_bits(0xbc82cc4c1f8ba966),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd6aa9d7dc77e17),
            f64::from_bits(0xbc738b470592c7b3),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feddb13b6ccc23c),
            f64::from_bits(0x3c883c37c6107db3),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd7088530fa459f),
            f64::from_bits(0xbc744b19e0864c5d),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fedc8d7cb410260),
            f64::from_bits(0x3c76b7872773830d),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd766340f2418f6),
            f64::from_bits(0x3c72b2adc9041b2c),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fedb6526238a09b),
            f64::from_bits(0xbc7adee7eae69460),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd7c3a9311dcce7),
            f64::from_bits(0x3c19a3f21ef3e8d9),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feda383a9668988),
            f64::from_bits(0xbc85811000b39d84),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd820e3b04eaac4),
            f64::from_bits(0xbc492379eb01c6b6),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fed906bcf328d46),
            f64::from_bits(0x3c7457e610231ac2),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd87de2a6aea963),
            f64::from_bits(0xbc672cedd3d5a610),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fed7d0b02b8ecf9),
            f64::from_bits(0x3c8800f4ce65cd6e),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd8daa52ec8a4b0),
            f64::from_bits(0xbc672eb2db8c621e),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fed696173c9e68b),
            f64::from_bits(0xbc7e8c61c6393d55),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd9372a63bc93d7),
            f64::from_bits(0x3c6684319e5ad5b1),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fed556f52e93eb1),
            f64::from_bits(0xbc880ed9233a9630),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd993716141bdff),
            f64::from_bits(0xbc715e8cce261c55),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fed4134d14dc93a),
            f64::from_bits(0xbc84ef5295d25af2),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fd9ef7943a8ed8a),
            f64::from_bits(0x3c66da81290bdbab),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fed2cb220e0ef9f),
            f64::from_bits(0xbc7f07656d4e6652),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fda4b4127dea1e5),
            f64::from_bits(0xbc7bec6f01bc22f1),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fed17e7743e35dc),
            f64::from_bits(0xbc5101da3540130a),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fdaa6c82b6d3fca),
            f64::from_bits(0xbc7d5f106ee5ccf7),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fed02d4feb2bd92),
            f64::from_bits(0x3c8195ff41bc55fe),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fdb020d6c7f4009),
            f64::from_bits(0x3c5414ae7e555208),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feced7af43cc773),
            f64::from_bits(0xbc5e7b6bb5ab58ae),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fdb5d1009e15cc0),
            f64::from_bits(0x3c65b362cb974183),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fecd7d9898b32f6),
            f64::from_bits(0xbc6f2fa062496738),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fdbb7cf2304bd01),
            f64::from_bits(0x3c69e1a5bd9269d4),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fecc1f0f3fcfc5c),
            f64::from_bits(0x3c7e57613b68f6ab),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fdc1249d8011ee7),
            f64::from_bits(0xbc7813aabb515206),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fecabc169a0b900),
            f64::from_bits(0x3c8c42d3e10851d1),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fdc6c7f4997000b),
            f64::from_bits(0xbc7bec2669c68e74),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fec954b213411f5),
            f64::from_bits(0xbc52fb761e946603),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fdcc66e9931c45e),
            f64::from_bits(0x3c56850e59c37f8f),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fec7e8e52233cf3),
            f64::from_bits(0x3c6b2ad324aa35c1),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fdd2016e8e9db5b),
            f64::from_bits(0xbc6c8bce9d93efb8),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fec678b3488739b),
            f64::from_bits(0x3c6d86cac7c5ff5b),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fdd79775b86e389),
            f64::from_bits(0x3c7550ec87bc0575),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fec5042012b6907),
            f64::from_bits(0xbc65c058dd8eaba5),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fddd28f1481cc58),
            f64::from_bits(0xbc4e7576fa6c944e),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fec38b2f180bdb1),
            f64::from_bits(0xbc76e0b1757c8d07),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fde2b5d3806f63b),
            f64::from_bits(0x3c5e0d891d3c6841),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fec20de3fa971b0),
            f64::from_bits(0xbc8b4ca2bab1322c),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fde83e0eaf85114),
            f64::from_bits(0xbc67bc380ef24ba7),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fec08c426725549),
            f64::from_bits(0x3c5b157fd80e2946),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fdedc1952ef78d6),
            f64::from_bits(0xbc7dd0f7c33edee6),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3febf064e15377dd),
            f64::from_bits(0x3c62156026a1e028),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fdf3405963fd067),
            f64::from_bits(0x3c706846d44a238f),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3febd7c0ac6f952a),
            f64::from_bits(0xbc8825a732ac700a),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fdf8ba4dbf89aba),
            f64::from_bits(0xbc32ec1fc1b776b8),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3febbed7c49380ea),
            f64::from_bits(0x3c4beacbd88500b4),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fdfe2f64be71210),
            f64::from_bits(0xbc7297ab1ca2d7db),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feba5aa673590d2),
            f64::from_bits(0x3c87ea4e370753b6),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe01cfc874c3eb7),
            f64::from_bits(0xbc734a35e7c2368c),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feb8c38d27504e9),
            f64::from_bits(0xbc81529abff40e45),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe0485626ae221a),
            f64::from_bits(0x3c8b937d9091ff70),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feb728345196e3e),
            f64::from_bits(0xbc8bc69f324e6d61),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe073879922ffee),
            f64::from_bits(0xbc8a5a014347406c),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feb5889fe921405),
            f64::from_bits(0xbc6df49b307c8602),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe09e907417c5e1),
            f64::from_bits(0xbc8fe573741a9bd4),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feb3e4d3ef55712),
            f64::from_bits(0xbc8eb6b8bf11a493),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe0c9704d5d898f),
            f64::from_bits(0xbc88d3d7de6ee9b2),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feb23cd470013b4),
            f64::from_bits(0x3c75a1bb35ad6d2e),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe0f426bb2a8e7e),
            f64::from_bits(0xbc8bb58fb774f8ee),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feb090a58150200),
            f64::from_bits(0xbc8926da300ffcce),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe11eb3541b4b23),
            f64::from_bits(0xbc8ef23b69abe4f1),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feaee04b43c1474),
            f64::from_bits(0xbc83a79a438bf8cc),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe14915af336ceb),
            f64::from_bits(0x3c7f3660558a0213),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fead2bc9e21d511),
            f64::from_bits(0xbc847fbe07bea548),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe1734d63dedb49),
            f64::from_bits(0xbc87eef2ccc50575),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3feab7325916c0d4),
            f64::from_bits(0x3c8a8b8c85baaa9b),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe19d5a09f2b9b8),
            f64::from_bits(0xbc633656c68a1d4a),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fea9b66290ea1a3),
            f64::from_bits(0x3c39f630e8b6dac8),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe1c73b39ae68c8),
            f64::from_bits(0x3c8b25dd267f6600),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fea7f58529fe69d),
            f64::from_bits(0xbc897a441584a179),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe1f0f08bbc861b),
            f64::from_bits(0xbc610d9dcafb74cb),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fea63091b02fae2),
            f64::from_bits(0xbc7e911152248d10),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe21a799933eb59),
            f64::from_bits(0xbc83a7b177c68fb2),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fea4678c8119ac8),
            f64::from_bits(0x3c81b4c0dd3f212a),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe243d5fb98ac1f),
            f64::from_bits(0x3c7c533d0a284a8d),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fea29a7a0462782),
            f64::from_bits(0xbc7128bb015df175),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe26d054cdd12df),
            f64::from_bits(0xbc85da743ef3770c),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fea0c95eabaf937),
            f64::from_bits(0xbc8e0ca3acbd049a),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe2960727629ca8),
            f64::from_bits(0x3c756d6c7af02d5c),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe9ef43ef29af94),
            f64::from_bits(0x3c7b1dfcb60445c2),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe2bedb25faf3ea),
            f64::from_bits(0xbc514981c796ee46),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe9d1b1f5ea80d5),
            f64::from_bits(0x3c8c5fadd5ffb36f),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe2e780e3e8ea17),
            f64::from_bits(0xbc8b19fafe36587a),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe9b3e047f38741),
            f64::from_bits(0xbc830ee286712474),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe30ff7fce17035),
            f64::from_bits(0xbc6efcc626f74a6f),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe995cf2ed80d22),
            f64::from_bits(0x3c77783e907fbd7b),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe338400d0c8e57),
            f64::from_bits(0xbc8abf2a5e95e6e5),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe9777ef4c7d742),
            f64::from_bits(0xbc815479a240665e),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe36058b10659f3),
            f64::from_bits(0xbc81fcb3a35857e7),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe958efe48e6dd7),
            f64::from_bits(0xbc8561335da0f4e7),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe3884185dfeb22),
            f64::from_bits(0xbc7a038026abe6b2),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe93a22499263fb),
            f64::from_bits(0x3c83d419a920df0b),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe3affa292050b9),
            f64::from_bits(0x3c7e3e25e3954964),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe91b166fd49da2),
            f64::from_bits(0xbc63be953a7fe996),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe3d78238c58344),
            f64::from_bits(0xbc80219f5f0f79ce),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe8fbcca3ef940d),
            f64::from_bits(0xbc66dfa99c86f2f1),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe3fed9534556d4),
            f64::from_bits(0x3c836916608c5061),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe8dc45331698cc),
            f64::from_bits(0x3c61d9fcd83634d7),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe425ff178e6bb1),
            f64::from_bits(0x3c87b38d675140ca),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe8bc806b151741),
            f64::from_bits(0xbc82c5e12ed1336d),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe44cf325091dd6),
            f64::from_bits(0x3c68076a2cfdc6b3),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe89c7e9a4dd4aa),
            f64::from_bits(0x3c8db6ea04a8678f),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe473b51b987347),
            f64::from_bits(0x3c6ca1953514e41b),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe87c400fba2ebf),
            f64::from_bits(0xbc82dabc0c3f64cd),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe49a449b9b0939),
            f64::from_bits(0xbc827ee16d719b94),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe85bc51ae958cc),
            f64::from_bits(0x3c845ba6478086cc),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe4c0a145ec0004),
            f64::from_bits(0x3c52630cfafceaa1),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe83b0e0bff976e),
            f64::from_bits(0xbc76f420f8ea3475),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe4e6cabbe3e5e9),
            f64::from_bits(0x3c63c293edceb327),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe81a1b33b57acc),
            f64::from_bits(0xbc85dea12d66bb66),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe50cc09f59a09b),
            f64::from_bits(0x3c7693463a2c2e6f),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe7f8ece3571771),
            f64::from_bits(0xbc89c8d8ce93c917),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe5328292a35596),
            f64::from_bits(0xbc7a12eb89da0257),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe7d7836cc33db2),
            f64::from_bits(0x3c7162715ef03f85),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe5581038975137),
            f64::from_bits(0x3c84570d9efe26df),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe7b5df226aafaf),
            f64::from_bits(0xbc70f537acdf0ad7),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe57d69348ceca0),
            f64::from_bits(0xbc875720992bfbb2),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe79400574f55e5),
            f64::from_bits(0xbc80adadbdb4c65a),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe5a28d2a5d7250),
            f64::from_bits(0x3c857a25f8b13430),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe771e75f037261),
            f64::from_bits(0x3c75cfce8d84068f),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe5c77bbe65018c),
            f64::from_bits(0x3c8069ea9c0bc32a),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe74f948da8d28d),
            f64::from_bits(0x3c019900a3b9a3a2),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe5ec3495837074),
            f64::from_bits(0x3c7dea89a9b8f727),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe72d0837efff96),
            f64::from_bits(0x3c80d4ef0f1d915c),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe610b7551d2cdf),
            f64::from_bits(0xbc7251b352ff2a37),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe70a42b3176d7a),
            f64::from_bits(0xbc7d9e3fbe2e15a0),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe63503a31c1be9),
            f64::from_bits(0x3c61248f09e6587c),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe6e74454eaa8af),
            f64::from_bits(0xbc8dbc03c84e226e),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe6591925f0783d),
            f64::from_bits(0x3c8c3d64fbf5de23),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe6c40d73c18275),
            f64::from_bits(0x3c625d4f802be257),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe67cf78491af10),
            f64::from_bits(0x3c4750ab23477b61),
        ),
    },
    Anchor {
        c: DoubleDouble::new(
            f64::from_bits(0x3fe6a09e667f3bcd),
            f64::from_bits(0xbc8bdd3413b26456),
        ),
        s: DoubleDouble::new(
            f64::from_bits(0x3fe6a09e667f3bcd),
            f64::from_bits(0xbc8bdd3413b26456),
        ),
    },
];

pub(crate) const K_TAU: DoubleDouble = DoubleDouble::new(
    f64::from_bits(0x401921fb54442d18),
    f64::from_bits(0x3cb1a62633145c07),
);
pub(crate) const K_INV_SQRT2: f64 = f64::from_bits(0x3fe6a09e667f3bcd);

pub(crate) const K_SIN_RESIDUAL: [DoubleDouble; 5] = [
    DoubleDouble::new(
        f64::from_bits(0xbfc5555555555555),
        f64::from_bits(0xbc65555555555555),
    ),
    DoubleDouble::new(
        f64::from_bits(0x3f81111111111111),
        f64::from_bits(0x3c01111111111111),
    ),
    DoubleDouble::new(
        f64::from_bits(0xbf2a01a01a01a01a),
        f64::from_bits(0xbb6a01a01a01a01a),
    ),
    DoubleDouble::new(
        f64::from_bits(0x3ec71de3a556c734),
        f64::from_bits(0xbb6c154f8ddc6c00),
    ),
    DoubleDouble::new(
        f64::from_bits(0xbe5ae64567f544e4),
        f64::from_bits(0x3afc062e06d1f209),
    ),
];

pub(crate) const K_COS_RESIDUAL: [DoubleDouble; 5] = [
    DoubleDouble::new(
        f64::from_bits(0xbfe0000000000000),
        f64::from_bits(0x0000000000000000),
    ),
    DoubleDouble::new(
        f64::from_bits(0x3fa5555555555555),
        f64::from_bits(0x3c45555555555555),
    ),
    DoubleDouble::new(
        f64::from_bits(0xbf56c16c16c16c17),
        f64::from_bits(0x3bef49f49f49f49f),
    ),
    DoubleDouble::new(
        f64::from_bits(0x3efa01a01a01a01a),
        f64::from_bits(0x3b3a01a01a01a01a),
    ),
    DoubleDouble::new(
        f64::from_bits(0xbe927e4fb7789f5c),
        f64::from_bits(0xbb3cbbc05b4fa99a),
    ),
];
