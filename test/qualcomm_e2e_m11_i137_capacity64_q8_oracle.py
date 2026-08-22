"""Source-sealed host-Q8 oracle for the I137 64-step text campaign."""

from __future__ import annotations

import codecs
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Final


REPO_ROOT: Final = Path(__file__).resolve().parents[1]
ORACLE_SCHEMA: Final = "helion.qualcomm.e2e_m11.i137.q8_capacity64.v1"
SEMANTIC_ORACLE: Final = "accepted_q8_host_numeric"
MODEL_STATE_SHA256: Final = (
    "dba84d2c855de566de82c528dfbb95cca860ca1e9fe345cfc0abbb53fb7460af"
)
MANIFEST_SHA256: Final = (
    "4ae4e58bcd19085ad738f38af476014e4d8e66b15a706ca5f76b7b73962ea8a0"
)
ASSET_BINDING_SHA256: Final = (
    "87d16f8cf3687a698aa4ad0c5e82477bc29d8d3f2bb9e0dc889dbab2fedc35e4"
)
Q8_CONTRACT_ID: Final = (
    "torchao.int8_dynamic_activation.int8_weight.per_group_256."
    "symmetric_weight.asymmetric_activation.v1"
)
TOKENIZER_REVISION: Final = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
SOURCE_SHA256S: Final = {
    "helion/_compiler/qualcomm/resident_gpt2_generation.py":
        "14296284833d64369ab4e4d4a482f90fb1d665301ab2992a73c1a8018325e25f",
    "helion/_compiler/qualcomm/resident_gpt2_text.py":
        "27b9d0f6d574f7f2b9f1482d33dffa473528e7ba058f9b58e155d1c2333ab83f",
    "test/qualcomm_e2e_m2_reference_runner.py":
        "2ae93c13ae7409ce9fb70a69f437111190e419ecd330f8472f0990e8698a7577",
    "test/qualcomm_e2e_m11_r0_canonical_prefix_board_driver.py":
        "b8cb067c3964b5838fa311015ad93ffc8f705159db21d9a4368dd056aad96078",
    "test/qualcomm_e2e_m11_i137_capacity64_text_contract.py":
        "c62cc98f25d4a32ba74bbf60b6e7a8a526e57b0287ae89afb5d262cd08e2f6ff",
}


@dataclass(frozen=True, slots=True)
class I137Capacity64Q8Oracle:
    schema: str
    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    generated_raw_byte_hex: tuple[str, ...]
    expected_text_deltas: tuple[str, ...]
    generated_text: str
    transformer_steps: int
    ingress_sha256s: tuple[str, ...]
    logits_sha256s: tuple[str, ...]
    numeric_operation_count: int
    materialization_count: int
    arena_count: int
    temporary_count: int


_INGRESS_SHA256S: Final = tuple("""
dfca886828b0a517a1eaae70487166f46e676d385aa795105d405111c4ea6336
fb06b464d8a7898a463acedc9f686251c66a3194f64be46ff414adbf4a777273
dd302c93f5f351b21d4edf0148a8478784d74799ecb5fb31af061047af482534
7c6cb11c573c2a526e51366ca801a7499b87d1e2c606ffb4689ab52e2ce26afd
5a1a3c735ad55a4ee2c0116e9e5abde88311a1fc39d10939d5d2c599b17baf95
12bb756cffb61eaaf2357becef7a3853e59b9c9e751e7a48a52989afb5e3a0ff
428e5a205c715c08ccf8579d2b43ee471c9e45325304b6e78b98387c2bb21039
44b55a6e09de6dc5228571db8c79a9e650f619140d1064035f04687b4345d1cd
ea1e588dece2e38179cbe2ef65229c93d6e8a9bb77e76c4349837bb118dccc99
1ee4662e29d36b537b9d5d4996b0084b9fdaa02b45ac69c241ac1a4504979d4f
ee46bfbd7c18bf427780d912fcc6cb536b5752eaf8b1099bf38fb456456f1ae1
38ec52c5d495697a5a4ac3c32350f5645497e9ba5a2b2587a1358e81392e4a27
58e9f9e18aef55eeacda9a7333ac0e88893e449cc80204bc93f67bd5e4e19c5f
eecc7fb58f434c6d6d35864cbe7f1804478644cd01b2b87c639f88d2779feae1
cdcd99f300f2b6a0d749e9f40686fd976a9eb0ce547e41eecd669962337b9e76
204f6394e35a4bacd6a5e09fb330a722f5c138e107bf434ccf8b58f5a0d09ab2
319021e1bd4ef8b0381acdd90eb733d918c41dc3260ba9d0f874940a95ffeaf8
d9df8ae7712da3c31c4b6b920436ef648bb36b0145c5db928ef6d2b49c5eb5ea
8be12b82ade4822a35454123890655c8ecda6406d2fc5029ba0fd92cb8d24c8b
16b0488db7329e8cc931231774025019b37f41b7085d043eb1a8e6e2ca067e26
91655a27678c169c36b28d16afdf304f7084ae898c6a8a6177b3c5994c22a5c4
a2db8d1b6629e4d986af88617438611ca09d0aa08693a3f6d34a8b7b0d63a7a8
e0d5b4b1e27868b71d239b3b4dc70f316f3e29b3e7cd28d11139d1565e32b5d2
1ea91f2ee66c0fd87a24d58851e39dea19ac1e7f2ee717d2bd4b25584e8da08a
a4c7c70254137d9701de49c1910f87828b88017c92aaf4e259d15f84f123267a
83d090a95ce5a539899cdcdb46cbe93c95781e9e084460dfecf4cf543202d869
40f5c18503ddefee0e5213e29c710ab58e931b57fe44b1d36f3e88da942d6136
f36fe0d68d2765ae4163b7761b5d8850b1af1eb0b54ea69f53ffeb51a43aee3b
38b0b02c3c1455f17f0652911cf6693e2d9288f77e8d27a39845e2d925d60c4a
20158738b3e91dcc144cce92a6968bfcc302552198450705f631dc4d53ec2362
de824c937107ebaa835764a0a429b0d47d5d0ab559efced968c4a88faa02fa3c
8e27460bdc2d9e770890293b22b982cf88cd8703e588171311b1662d15dd7237
6e18130f89f4b6a54b9f5bda1c5299f5281cb63acd9aee4e7ffc571155c54581
9772e5c0f442106546b5bf415c886d7917cec3d8ec5d19fbf75be531ff21ebf0
b9df5e64542f88a9680e2e6a7c33ed60211663416c322b42de1f9fcc389aae14
fe8f4fe83e48c84fe66947384e7cf18476a3af803e7ca08f15d7460b2600b941
5453504f74297fdfbc5f94cd59e3e4b69b90db4da8df7cab309dc4222f45e810
255ba967b07fb015e126dfd3e138f39a8b096876450009cf1d3ac5d8824e11c1
59ea1711a3726f160d6eba203573810e3fc465a44be38a1b7d3fd964da0a9bc0
57a7016f4fbe11e0918c6de3e7254a38204f527d2fa7e6b8fa88015a7e50e2af
30da34038b8392dd8aed2a8d7abefe86b8049403aeabe64a871fc92ab772524e
05a997aef17bc2ccc0652965ba6b503f25ffa9fe097d0495cbca02ae38f8629a
a3abc37f6bb59640d4b33e31d6a5ed3a6f09ae9499085e1ad2d2213f383d7b78
6f7e2689f9f5d4a7be3df2ec6aff923142ec08bb2f2c30b35522bf88a90bc299
f607331e9d5da7d3d4ab94e94adf5d2e86829fea9d0c2a9a13c50074f4612674
fd9b04095ece55a485d98980eac89d41bf74bccc152318156da682fb6d4c5ead
afe6c21af7eef5d660d833eb031a65196a5eee8e42916bd0959a32a19d5eafe8
189172a8d4c331a990334d4dc2bed6fce7a90e22941c31e784a97ec66f2f344a
2bfeaec1aa061211f3fe945498fbaafe8473d1208c41e7507058cd6e8d74ca67
791c76824df8161ec17f61fe50e78705de0a00963049b71a0066eecb189ee531
e75469564d921115127051ecdca3077ed87789a4677011c700bc3bbd66b36444
b7a0df714ffe6d8276f0c2f63d2ab4237868fb4d676fe02de61e5b8bc31df3f2
68397e20cac4ba2cb6e736a495833bc5102c0a344a0f64514b343a9d6d3ac6f7
7cf0c489ecd00cdb3e60aa0026dbd37edea9cb1741e20bf80729e258899dff41
5df1bd9cf6927670d22b7b175469fdd2fa06468f4dd39932d9cd981319674e98
a9217ec5685127a822391215f25b16dd89d33e09454acbf6a2bca6fe6faee8c6
34e3fc3e260a216b9a5219f1d0936a5d5a35a4057f8584c8254271bd1f15895c
ac9f8e1164ac725fe766ea7bd33ad8a841da7c67ad02deca69fb503e2a65c952
cbad9712e037afae8a9e3d899eb1978185bdb45dee8b8fe5aad2465e04c97076
e102d3589e1e51c5d7b19c88f0bb0371b679bab7754f0094e8b21fb2329d22b4
2fbf0a7e26b94585dff426a7e776d18f62fc69f18f2f41f8f49bbc9a5dacfeda
e02a92253d4ec3d629a84c7d98df875504a2dbeee929132ee47389000ceed4b9
ca59dd8846c9c4fdf9665a4c7adacf5b8d46e9bea697efb8700fd3b669d5536b
a8785e828dac2a9153133b7e5aed0565c00f79877488ba6000eab5f447b20c12
""".split())
_LOGITS_SHA256S: Final = tuple("""
02f40d041849a424b010f66c19cedcde2548aa589194d033b6f28cfd5ec088ea
f1a76ec1887189c7e5d762e3a782e1ba1f8360308830971f473a733de82179fa
340cb703be812cfb06ca9a07b0f0795197e280143792689ea99a76fd37d2a4b1
a080c5740c29f63b398c67424577da1d22daaacfc5e7f612f570e338dc59c47f
54c97575daeedf553ba33abba2ce6b79f5f3f59afc2e99b7798c3212b16d05f3
7b0c75fa68e12712cea3f55f4b0fe2628bafc7c2ddf1f804e7c7a897b3d4ff20
477149bf19682f0794f13bffa9899df32b06449e020e94da78952c50dcbaf008
9d4545224d9f3db1703555c5a3261fdad31d1942a598199a0caa9c21b1b99c9e
d829103cd8f903e672f6ac7067120cca82c97f464b7ea11b64025404cd3d8c1e
1f0e11ad53de0366fb5f489b5eb809bb7be0efedbbc509757974d1ac99f71fa9
58f8091399f45d9503d5572df4908971e2ffd1609a52302c8c0f686b934f5ad1
daa2784588fab582de206065fa993a72b95688230fce3b1b2452ff53b4e96709
385d8cc7f0185882549e63299aeee61e6a4d99ba014c041c749546d754267c1d
a8ae824e9eee9bf30affc23b8f477e792b4830185ae3c05842c2a15806436fcc
331b457dd4e70caa246e4ed50f6245e80ab1e02847b0cfa6621c11001aaad66c
2c03b0a4583812353fe803ed01930b8bcac4ab323b1ad4a1b53085db38c7786c
0aa2aa169d9b02d144b398bb2d7754d1869f4cf1e5bb3d21a3289858dd5ddd05
313b7089df343ee702b9d7428a57a64584760ec19d158fb392d41f3398d240a3
563b128e9de278637a778dcda5ee363d474fed8ee521700fdc5db34afe4601b6
5226467d1b2dcedb4941808c2490565b9a689daaef3169ee02933e2a334a6fba
ddd8968e80228f648f0f0c1bbb50d0389641425f686e34cfe19c9bc8cce1b6b1
27d0e7b12b70e94bc7feb13c6b43dfff65a6ccc486066d58668c7d1b7a7d5514
bcee1c2fac10ef2451863d6e0f9b439719f4697470224df0a6a3840256d36a46
537b5f0b1566b94a415e999fdae980cafd2203a1443bce6be55dd9d1ba792b94
8c0b14f0c3ed104ef9d3513ae0c4d374e00233246128dcab8fddcf3e0152baa2
57767cc47989dbd57173a32fe985bbb7bf461fc83c37e251ed82a984d059c7cb
7fd22c32fd973fea701dc47a4552ec907de589c4b1c6a52a046c379a73eb5ec0
5e12db325cb1a2a891bfeb41717a38b390e0103deabdff5c4285862ca05cb886
68ff4a435c9d6a30e99b9c6d43bdc7d48d039a6323479c80bc3ec76ad0ec199a
5e8890acde6c1a2835fef206718b3f8a5c7fb0887b3c4fcfa2c049d0269875c0
7655ce45cbfdbcd601a1b25d58bed8fd7aa87d3b949cfab88a3cd87ba19bec7e
7d4c25d36a3299fd16c5a4d105fa33037eff3275cf6339dd7391e886038ba543
b322e0c3d31e5bc2e2fe6d58ae01f88689dd0b783d4f5726442d373a036423ac
b4f09439becbf1a7a70d3c2924e3f83dae46d91e415200fed3a56ea743800418
5f7571e21329205c4df24538224eb6f5707dcd8c9b6ca109ecda6d1ec53d1be3
f268b8f6b5a5124b442fce981b92be19c09dea13c5eca5dfcd256bf273cef32b
f2a673b758c79cb6379bfaa82e5e6cbae20a7a09a3eaa15db921d1389fd67d0c
0b8809c9783c62b30b838bd32c03f8b68d0ea3027a34683129d5147fc60d81e0
c9201ece37200e1d26c8f5f9c6e50235f7d33750cc28068c1c0307711838ad45
d90c764f5e1b344639c17b42e16ef6fa5a227658e2a124b6e5c982cab6c64214
c4652b6682bbee82ad1dced73bc30246aa3f7f466199886b8a7194906ca3c0bc
4a292cb493e302701904376ca563089f63a1cbc841f036e51d0361fe611499a5
85cac21641ed5c0b08ad5066cf4bbcf8915ced1c79e3d805a41eab400d3525d3
c726ee67873dabf55bbb31af62057fa6e3dd21aadc3e6740d46d2da5c82d88fe
1710f55df21e19b8c2a174a556b6b99ef212207167ada0d300d0b935438549bd
b48c946905ee9a0b03c8d7e38545acb9c5d4c22bccd8eb7e30a85639a3233f28
a991e6b969ec053f6b673692a8ce61246f4892b00af1891a092249576d13e81a
a4e9bd44bf85b1fa2d8f6a102378ec5397a8c9e89ae8bc8b814ee61d48ba7d45
05f659a6c2e2d8785e4c9bd82414c5ac47ccb8dd67e4c20913ab94fb637a9e0e
b2b02bd1d75fb2518ca25e9bdffcc5465763633d35600b6ba3a1606519486b25
3f3e0d119de1116176a4d4d1e7d2699194dcb60bbb0000b2f1edd8ce5b125337
2efd3ec20514452b752418c3ac81bb36c8d639d82bc256f04766590aff6cae3d
c8e33f4e6e671b4fc777d11a0a145058e7a115f99903fcd8d8758b69aad4c238
34c772599fce8569b104fac814210a1da6b03ee3c8b82ab32a903423507230a0
d8412e8792adf225aa98bd0a0100dc3ad412b3502b2e1cbf64b4c9723ef79806
dee2bbc18dff359bde32a04f4cf3bec6a6438b065c4e12e8cafca56f9148f9b7
1def78304549fa2f00e5bd7919ed5235003e6d651356643b771532b7e9480eb6
37073f664bfe414ca18ada9d3bceaabfabee8840965f7f8cbdb8de92cfe4b13b
""".split())

if (
    len(_INGRESS_SHA256S) != 64
    or len(_LOGITS_SHA256S) != 58
    or any(len(value) != 64 for value in _INGRESS_SHA256S)
    or any(len(value) != 64 for value in _LOGITS_SHA256S)
):
    raise ValueError("I137 frozen digest inventory drifted")


def _build_record() -> I137Capacity64Q8Oracle:
    from test import qualcomm_e2e_m11_i137_capacity64_text_contract as contract

    case = contract.I137_CAPACITY64_TEXT_CASE
    return I137Capacity64Q8Oracle(
        ORACLE_SCHEMA,
        case.prompt_token_ids,
        case.expected_generated_token_ids,
        case.expected_generated_raw_byte_hex,
        case.expected_text_deltas,
        case.expected_generated_text,
        case.transformer_step_count,
        _INGRESS_SHA256S,
        _LOGITS_SHA256S,
        16_960,
        64,
        15,
        19_328,
    )


I137_CAPACITY64_Q8_ORACLE: Final = _build_record()


def verify_i137_source_seal() -> None:
    for logical, expected in SOURCE_SHA256S.items():
        path = REPO_ROOT / logical
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(
                f"I137 source seal path is not a regular file: {logical}"
            )
        observed = hashlib.sha256(path.read_bytes()).hexdigest()
        if observed != expected:
            raise RuntimeError(f"I137 source seal drifted: {logical}")


def validate_i137_q8_oracle(
    prepared: object, tokenizer: object
) -> I137Capacity64Q8Oracle:
    """Replay all 64 host-Q8 steps from the caller's prepared model."""
    from helion._compiler.qualcomm import resident_gpt2_text as text
    from test import qualcomm_e2e_m11_i137_capacity64_text_contract as contract
    from test import qualcomm_e2e_m11_r0_canonical_prefix_board_driver as r0
    from test.qualcomm_e2e_m2_reference_runner import BoardFreeQ8ReferenceRunner

    verify_i137_source_seal()
    r0.verify_prepared_unchanged(prepared)
    receipt = prepared.prefix_result.asset_receipt
    anchors = (
        receipt.model_state_sha256,
        receipt.manifest_sha256,
        receipt.binding_sha256,
        receipt.quantization_contract_id,
    )
    if anchors != (
        MODEL_STATE_SHA256,
        MANIFEST_SHA256,
        ASSET_BINDING_SHA256,
        Q8_CONTRACT_ID,
    ):
        raise RuntimeError("I137 prepared Q8 asset identity drifted")
    if (
        type(tokenizer) is not text.PinnedLocalGPT2Tokenizer
        or tokenizer.seal != text.PINNED_GPT2_TOKENIZER_SEAL
        or tokenizer.seal.revision != TOKENIZER_REVISION
    ):
        raise RuntimeError("I137 tokenizer identity drifted")

    case = contract.I137_CAPACITY64_TEXT_CASE
    frozen = I137_CAPACITY64_Q8_ORACLE
    raw_bytes = tuple(
        tokenizer.token_bytes(token_id)
        for token_id in frozen.generated_token_ids
    )
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    deltas = tuple(
        decoder.decode(raw, final=index + 1 == len(raw_bytes))
        for index, raw in enumerate(raw_bytes)
    )
    if (
        tokenizer.encode(case.prompt) != frozen.prompt_token_ids
        or tuple(raw.hex() for raw in raw_bytes)
        != frozen.generated_raw_byte_hex
        or deltas != frozen.expected_text_deltas
        or "".join(deltas) != frozen.generated_text
        or "\ufffd" in frozen.generated_text
    ):
        raise RuntimeError("I137 tokenizer replay drifted")

    runner = BoardFreeQ8ReferenceRunner()
    result = prepared.bound_model.generate(
        runner,
        frozen.prompt_token_ids,
        max_new_tokens=case.max_new_tokens,
    )
    observed = (
        result.generated_token_ids,
        result.resident_token_step_count,
        result.ingress_sha256s,
        result.selection_logits_sha256s,
        len(runner.numeric_operations),
        runner.materialization_count,
        len(runner.arenas),
        len(runner.temporaries),
        all(arena.released for arena in runner.arenas),
        all(item.released for item in runner.temporaries),
        runner.runner_close_calls,
    )
    expected = (
        frozen.generated_token_ids,
        frozen.transformer_steps,
        frozen.ingress_sha256s,
        frozen.logits_sha256s,
        frozen.numeric_operation_count,
        frozen.materialization_count,
        frozen.arena_count,
        frozen.temporary_count,
        True,
        True,
        0,
    )
    if observed != expected:
        raise RuntimeError("I137 Q8 oracle replay drifted")
    r0.verify_prepared_unchanged(prepared)
    return frozen


def replay_i137_q8_oracle() -> I137Capacity64Q8Oracle:
    """Rebuild and fully replay the frozen host oracle without a board."""
    from helion._compiler.qualcomm import resident_gpt2_text as text
    from test import qualcomm_e2e_m11_r0_canonical_prefix_board_driver as r0

    prepared = r0.rebuild_m10_prelock()
    tokenizer = text.load_pinned_local_gpt2_tokenizer(
        Path.home() / r0.SNAPSHOT_LOGICAL
    )
    return validate_i137_q8_oracle(prepared, tokenizer)


if __name__ == "__main__":
    replay_i137_q8_oracle()
