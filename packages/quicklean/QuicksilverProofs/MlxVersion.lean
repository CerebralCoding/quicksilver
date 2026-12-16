/-
  MlxVersion.lean — Exact Stock MLX version, commit, and SHA-256 source pins.

  Every formal equivalence theorem and counterexample in `QuicksilverProofs` is
  explicitly pinned to these concrete MLX source versions (never generic "MLX").
  If upstream MLX changes, `verify_mlx_pin.py` immediately detects which modeled
  files changed SHA-256 and therefore which Lean proofs must be re-verified.
-/

namespace QuicksilverProofs

structure MlxFileDigest where
  relPath : String
  sha256  : String
  deriving DecidableEq, Repr

structure MlxSourcePin where
  name        : String
  semver      : String
  gitCommit   : String
  gitDescribe : String
  files       : List MlxFileDigest
  deriving DecidableEq, Repr

/-- Exact SHA-256 digests of the 28 modeled Stock MLX 0.33.0 source files. -/
def mlx_v0_33_0_modeled_files : List MlxFileDigest :=
  [ { relPath := "mlx/array.cpp"
      sha256  := "1b00e14138d085ae990c2db3f97a8bf28315ea46218d7ee7f9bcade22977a643" }
  , { relPath := "mlx/backend/common/utils.h"
      sha256  := "5b2a8ce595ffbcc2f2f6e8f95a59cb944805d18bda67723dcd0244e904424661" }
  , { relPath := "mlx/backend/gpu/primitives.cpp"
      sha256  := "58d12d8af8b12c329253b819bae70de1e58a0e6276aa5c1d06c28f1d54966a44" }
  , { relPath := "mlx/backend/metal/copy.cpp"
      sha256  := "c8fcd5a6b169f7056d41880f55cc10af0808d96754f7755000a05d29b201cc40" }
  , { relPath := "mlx/backend/metal/matmul.cpp"
      sha256  := "c8b874ced0c58bccab0e03b57f07cbc9336fe9125529552747b01576f1fa068c" }
  , { relPath := "mlx/backend/metal/quantized.cpp"
      sha256  := "2b642e96c08d3d466ceb66a111e647889b83c48ffd2662300fe780606527e0a1" }
  , { relPath := "mlx/backend/metal/scaled_dot_product_attention.cpp"
      sha256  := "a2fac3c3bffd7f0ae026236148ae1b569509c4031de1811250a948fb4f8753ca" }
  , { relPath := "mlx/backend/metal/kernels/gemv.h"
      sha256  := "4d72d35da3662554fe46c869691d188c407c56ffd62d3876a6df046ad014a551" }
  , { relPath := "mlx/backend/metal/kernels/dot.h"
      sha256  := "24ca982ca5558e43100be7d6dc08722b512b06461c8460d14134eb78f52431ba" }
  , { relPath := "mlx/backend/metal/kernels/quantized.h"
      sha256  := "3bcdd29bb52f35d1a3cbc6caebda990ba3033e5448e3e7ccb5e25c028ba4cbea" }
  , { relPath := "mlx/backend/metal/kernels/quantized_nax.h"
      sha256  := "749123cc2105b7d347b34f1cf7c2437635fd986a49f5610e42fc2a9e657f1017" }
  , { relPath := "mlx/backend/metal/kernels/steel/gemm/gemm_nax.h"
      sha256  := "8f8d11f3c29e30dbfcaa6799963edd5fb71b81f912c4f3494e294d3002e3d337" }
  , { relPath := "mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_thin_nax.h"
      sha256  := "522427d40a251eb5d4bd5055d255d8eab7aa545ae6b97133027de388174870ba" }
  , { relPath := "mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_splitk_nax.h"
      sha256  := "9486b177261f657bceae6437a18d412a0e361c3e6b418c78b4c067b463c84597" }
  , { relPath := "mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_splitk.h"
      sha256  := "2ada2a7ea548f6c4b0e7962b4a2f163e8a212620ecc46e078a06647df12b0635" }
  , { relPath := "mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_fused_nax.h"
      sha256  := "149ffe9006edd26daf8c1379ced976f39d929c2cf7cdb57d075be24fc1779765" }
  , { relPath := "mlx/backend/metal/kernels/steel/attn/nax.h"
      sha256  := "fb10bcae44095e9fed5c81213d03527dd5fe5ac11be11ec7784bd357c6f317ec" }
  , { relPath := "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h"
      sha256  := "4c8d4c7b8126cfcf24e4c0867fc2213c3f66fef78849acc2372a07795f864baf" }
  , { relPath := "mlx/backend/metal/kernels/sdpa_vector.h"
      sha256  := "1219c25c7c90c89624e97715721969c6319551015eafd5ffd86bf89d6c85506f" }
  , { relPath := "mlx/backend/metal/kernels/rms_norm.metal"
      sha256  := "b2e04e377fdad1d645581f9beeaf9cbb06d1ad32926161e06cbc15240caf12bf" }
  , { relPath := "mlx/backend/metal/kernels/rope.metal"
      sha256  := "2b35221ebea033ff43100b85eaaddec5c0e34e3cfd52e7c692573764b2b7d0ab" }
  , { relPath := "mlx/backend/metal/kernels/softmax.h"
      sha256  := "cb233fe42a7358f5f658c9a1ef52cd2ee9dd3786ddfad01793a976d58f4d4051" }
  , { relPath := "mlx/backend/metal/kernels/softmax.metal"
      sha256  := "d19231c66973edc3944f12529d1cc393029e7f7262b914907c710ef9dbcb39e2" }
  , { relPath := "mlx/backend/metal/kernels/reduction/reduce_row.h"
      sha256  := "8045c77cb0dde4f97a77ddcdcfad825ccf855928d31369a1dc1832629a63da50" }
  , { relPath := "mlx/backend/metal/kernels/reduction/ops.h"
      sha256  := "78d06730fc9564a73944e7f1fe3897d25c8789b28a939bf418e1968db311da41" }
  , { relPath := "mlx/backend/metal/kernels/binary_ops.h"
      sha256  := "a24eaa4b610224d5f296c0a8b7a1317561b569f70c11c4b95c4aea8f484370a9" }
  , { relPath := "mlx/backend/metal/kernels/utils.h"
      sha256  := "e40473c36e2f2e7ba250b29e8dbbe3c150ce207379e57a2818e916b343e9f2cf" }
  , { relPath := "mlx/backend/metal/kernels/bf16_math.h"
      sha256  := "1f374f8380f756eb89acf6a847741cb8fecbe642945e159fb6208d804cc06496" }
  ]

/-- Primary pinned Stock MLX target (`v0.32.4-160-g266a9bd01`, `MLX_VERSION 0.33.0`). -/
def Mlx_v0_33_0_266a9bd01 : MlxSourcePin :=
  { name        := "mlx-0.33.0-266a9bd01"
    semver      := "0.33.0"
    gitCommit   := "266a9bd0145351e3c5f95b8341a576ca1d61f1b9"
    gitDescribe := "v0.32.4-160-g266a9bd01"
    files       := mlx_v0_33_0_modeled_files }

/-- Upstream reference pin (`v0.32.5-28-g6f36d7e7e`, `MLX_VERSION 0.33.0`, byte-identical across all 24 modeled files). -/
def Mlx_v0_33_0_6f36d7e7 : MlxSourcePin :=
  { name        := "mlx-0.33.0-6f36d7e7"
    semver      := "0.33.0"
    gitCommit   := "6f36d7e7e099bc7927a0ac62f77e32d2bfa9359b"
    gitDescribe := "v0.32.5-28-g6f36d7e7e"
    files       := mlx_v0_33_0_modeled_files }

/-- Wrapper proposition binding a theorem explicitly to a pinned MLX source version. -/
abbrev PinnedTo (_pin : MlxSourcePin) (P : Prop) : Prop := P

theorem pin_266a9bd01_file_count :
    Mlx_v0_33_0_266a9bd01.files.length = 28 := by
  decide

theorem pin_6f36d7e7_file_count :
    Mlx_v0_33_0_6f36d7e7.files.length = 28 := by
  decide

theorem pin_digests_64_hex_chars :
    Mlx_v0_33_0_266a9bd01.files.all (fun f => f.sha256.length == 64) = true := by
  decide

theorem pin_paths_unique :
    let paths := Mlx_v0_33_0_266a9bd01.files.map (·.relPath)
    paths.eraseDups.length = paths.length := by
  decide

end QuicksilverProofs
