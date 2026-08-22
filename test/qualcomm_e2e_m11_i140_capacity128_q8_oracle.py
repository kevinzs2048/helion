"""Source-sealed host-Q8 oracle for the I140 128-step campaign."""

from __future__ import annotations

import codecs
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Final

from test import qualcomm_e2e_m11_i137_capacity64_q8_oracle as i137
from test import qualcomm_e2e_m11_i140_capacity128_text_contract as contract


REPO_ROOT: Final = Path(__file__).resolve().parents[1]
ORACLE_SCHEMA: Final = "helion.qualcomm.e2e_m11.i140.q8_capacity128.v1"
SEMANTIC_ORACLE: Final = "accepted_q8_host_numeric"
TOKENIZER_REVISION: Final = i137.TOKENIZER_REVISION
SOURCE_SHA256S: Final = {
    "helion/_compiler/qualcomm/resident_gpt2_generation.py":
        "14296284833d64369ab4e4d4a482f90fb1d665301ab2992a73c1a8018325e25f",
    "helion/_compiler/qualcomm/resident_gpt2_text.py":
        "27b9d0f6d574f7f2b9f1482d33dffa473528e7ba058f9b58e155d1c2333ab83f",
    "test/qualcomm_e2e_m2_reference_runner.py":
        "2ae93c13ae7409ce9fb70a69f437111190e419ecd330f8472f0990e8698a7577",
    "test/qualcomm_e2e_m11_r0_canonical_prefix_board_driver.py":
        "b8cb067c3964b5838fa311015ad93ffc8f705159db21d9a4368dd056aad96078",
    "test/qualcomm_e2e_m11_i137_capacity64_q8_oracle.py":
        "b12954074aa2ef5c3cea10caab33243860ae478baa022336836ac20a94d98ee1",
    "test/qualcomm_e2e_m11_i140_capacity128_text_contract.py":
        "790f7e884f42904e9f5524f5d198a8a156f2a025c1280e556517f176ed4bc50d",
}


@dataclass(frozen=True, slots=True)
class I140Capacity128Q8Oracle:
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


_INGRESS_EXTENSION: Final = tuple("""
6ae7f1f5f08e341f1196a9b1cb7716fdf972e123942fb4d09d13e5ac8031140d
c13a2a5592fddae48f934bbcd04361209924b34489725922a15807bcaecf960c
01f356a503fb0344320aa97ca63cec32cacacce47db07a5051d6838a4cb57b4f
a3c62364a134ad76198d7088e2ce33a8dc748c2406f6c61e30cec394df416781
19fc019c537c5d836641ea5ab33108689240f0239fb94864aa43668868f5e234
29043fec7143962be3c752c2db1a1afa64a9e1821eac6543d882fee257e8774e
04788b237ca5793e98def72e2d53f93ec14071e574b7ddbc61e2dc898a897775
589fd2fbc7d44a81ebb8f89cde3a6a8a1fe382a3cc1272031f940f94ef7ce241
037dfe84bce1234f4305fdecda91259f4500249bd9469ead20464b7117edf725
d3774d881dbf391ea1b36e99ead8a48e0d096af08f7a121afb68fbac88efe13e
0fab430e5cf665fd2258804edb715858a3ab893f70d948dc6efa51e42f6bbdc2
ad522daaa70d8ec857b7c25725b9fed333abff324315b9bbed34a24fc79c1757
5c890d25052d9b79a46c5de39809d5e9c94d83d3b438a01ea93a2243f5c63118
18525093afc614f96441e185f1d4e90b161017e6cb8d38a09cfe91673005d69b
ce94b8178e5c9d14e0f50d7c385f407d6f0b63192829a536b3f98904d0e52946
5856066c4687436be8f434dc028b137430071b17fbe2697a160f96e69fa1bd7b
d8122a3c09bf35dd0953e02c7f8f8701d1d0e119040b4a70bfe4be9d4ff0e6a4
d07b6fa5cb3c0c5117d6033127ebd48eeb5527252edbb0347c65bb1fbed5903c
85c940c0cfd224c9b63a5b4ebe6ecb7dbcb982d1790fb4505256e726d3e692bc
b3578a1c6821bb004fa2e041fa6d7254ce45e38af4b794132ad12ca672821549
f1c4ad2e1ec399634761eec214620657db6e474b236101ff35f9e4ff918268ed
c6d0ce26c0ff2a4b5bfe55d8168efb8b6e2771226cecc3a34460cc8c26a6c623
7eddeca5d579966aa6d9abcc051664eceb4877352ee2ca54b7b6d420385cfd84
85c857fc2b0cf6724e4fb349d7db7ed04c7dd36bc39f28ef578889fbd64918cc
828e504f3f509617d8dfc0770bdd587ef437f78208a85ae54e4c36c8c389b41c
909f461535fcfee57ff3c0f3e24db9577571a59bb778f741d388dc094a8c89ef
a1a052397dacad0267a7fab677e8056b91b8c14fc7dbef5060261d4fd84dd111
34876a22d1ed85c89a1075636f62c13dabf551ae11a939b7d97b0a68bdb93db5
5dd54196c640a0db488b5fe6ff406a3e8a14cb7ce6c1ab0dda0357dec77d0fd5
aebe498de60271cfd69b27e2377fa8606fa047deb8cf1ba4758f7dec7d08f68a
60aa640d8e920c8d9f87a4e1459cecaa742768742ba6fba359eeaf179d49704d
2de85f130536e1826c2ac6be9b3763d7c08b1a33ff72eb318da8a0c87ad26b67
f4fc1c6044d2b13f6b2ae079c12834687e21b1672c274b71495ecbdba4e4578f
02e2e4514805511d629c38e3cb1dcf7458407af9cf4b624bb6cf7c5fbde6f065
de7da2efda4d17e69dc638f62098a838aeeac0228053885776028778d8da6c96
fc9fc04011355e466137310ee3d96f970b75ba02cbf242ba1f436165a25313cc
762e5df638563a1c0bab391aefbca54c73aad520866059c564abbe5f4425271b
3f4ef3732c5479c386382e92a76f673b1ca490053f52a665d1d50c64be92b94d
29a3147c5e5979adaac16a38709c2906ee16008c058c3f4991d50e854071ca6a
65b11293debf61f375d5cb50ae866041f13b6725a403ec5aa5eda0c6dbbd702c
5d4df6034377b7b02152752adb1fd88635c8ca6612c9623582e5321edcfef976
76974532bd597559067f11831a683a96568c6773fff5243e39b0f13dbe39f3ca
3276414779d79874e73eb159bec64c4c95e21052a8dfba20e287630a3b494407
59e8d6ba31d35734b02168d91906406754174036c95f7bf4f96a6eb70e59ce2f
67434960267ccac3bff2f55780bc38e991dad897bf46d4368701385e95c32cc5
d2a9b8ce7edf1005b22c795db8c305630bd55c429ae125df90b650fde3f78e32
fdd80c22c7bc325639eec35ca1b6257044fda4223dcf91bdf6e7c23422a2fc67
639766fd231dc81bf8bff72e31b6a9b3fb13d4a88e69dd971d7b0e1c44b941b5
71c39b9bd78a58ea971fb02326f11237f70b55a3056527c1b1a3023dc9e20403
9e4cbf02e7945cbdcd3c6a3fb509304a7f5346779596ffcbadacbfa2c9e28a33
7909b15f597151a242f5420f53bc3725cadc965ffc21cf2d1bd1d8d092b59871
324112dfc2dfa86ef93787ff910f279d45157d2a39124ba0e59de5672e07b98b
c6d350a2c8e2b43eb089f8529d6668911a585e8e33a930a36c8f04045f762555
d876e48d3731d90783206abcf14cab60200c4e144c35143897b7321b35dfa95e
86d346a6f6e3ac49c030c9f0c98f84a96efd26369d4820f2f1039a072961a290
ce1657d8b509890b034fc037505c3ed42e258421371c640272ae1bf09d54731e
4c098513e10ba04cc32e90ad1021f67cd7ecacc2d4a99585c29bed89e77fd3cc
f57b1c9c57f7105a020c96c5b6dde6f50156c942e1b86999b61264f403f4950a
0859d7c90d080e5819368bed360e57fbd116592f58db6129ebb57847fa3453cd
244f1d0b6f29cc4b802032d538ae03707d04dd54334bbcd1faaf7adc198b804d
59c456ff17f78452b8d859e4a44ebaab299168d58509b251426f0a10fa6074e7
b4b95b0516730ad575274d77ef130d52295166332e0e2b5aeaa09e8881676765
607633d1a4bb6d9b31bb55e605aeb1c78e6e56b292d8de9810349b207a975c54
2d129f06b9b9f3c237e0e4910d20dd0b865d1993eb75dfaec75bcfb67670bf42
""".split())

_LOGITS_EXTENSION: Final = tuple("""
a12d598e3d498b8015d6db96e0d543f297f458e7145ada5e02e47cc9b67c0598
4e7f0b7d2cf62b60c14f60e939fecd8ef325c6acd4cfd9722199625d4b0e0f43
470cc9143952f91fadfc81c352421bf7e6447a39550486d6260556a936b7adab
f2f92adf7fc3f156d70ce1315c94044108a4bfa50df854b0b6e1204569a1eb93
c9202fca136f6f64da9c0f68d74b16a5fc3e096de3b2e438a0ac33ca632939c2
febe0a50cd0c9bb3b2fe16d1f72f497197fb6f16f6a5204c4a227466b19d9c08
2f3208fed0195a1844924c6af1109b9127f5471e0148285d0e9d5f3d6f1ba58f
2f73b6abc7cf4af87bedb516d3895803f03bc733a0dc17281fa4eb9eaf7d3903
3894cfcbb9ac5214f84774dc73e88e855e03befee497d74ce6618fd9409ea1d7
da6764d39b066e2f1661b0044bcd1ee21c4b467cdc748418b0f2689bd7cd0032
c634b8ff3b544ae13d8c55edcc2b460532d8ad823b876e46beeb515f68002263
02ac4de507a7bca466000868f00e976e5aa7337c63565fe817004fd13c3c1972
c008bde8c69167e9fdd5884bbd65ff6f794ee0d4e07943db0f540c22458bf3e2
45bf01884d805794e308be371eda03356d49af569a0a38866d9b290b2e768e3d
a88058331970df7784811189feaa572342341c40fa5f4cfb86de29bad53495dd
6553b48cb6ab9ac59a9928e215c9b94b903d20c738c79d5c67b0664d44c01a5c
459149acc9555fa5104fe8be1a1d956da60975176e2b8c011c39a5eb332b899e
4a6641fa4a11d244c913e640c83fcca942fb994d2e8bd7d0204e3b7ed23df04a
95242a26c6618d4b5d5fa204f981465a772ae4f464c801e1a7245989a00f1395
3ea03ff0469b0d1ef3cd5b7e2b5812ec61b5dce7d4da951a06652cded6f49f43
6dd99de8bdeed815fcbcad14e5b95c46bf2a00993b5f0c2eeef34dbce2001d7e
77e3dde0054910c1c38978f018d212d552de68cfc5dc1f1c311f41439d00af33
427257276aaf94fd8a53bc56c64faffb2b0649bc504af042eb3e561d03c72d36
44455e8a9a3ed707efb1fc4d1be97ee7929f41d94e27663356b917aa02ae9b69
ade5df41a0dbd0cf9af87848714d3166d5bb26134c6b7abef3b4b6baa083afbf
6f0d9cf3b444fe3580af152cb11a0ba6bfcdbc456938a08167cb5b9be18bf7b7
aa5a9e8570e5d7ee9d36de5c9519273abcf047ae3096b9659a95c07debb75ca5
388304333fe7b39490da061615ebde78c27c201f973b37b0512d77b1fcc495fe
ca8d4831fca21d8e7e20f278ed573d2dac51f2db5ce516c956023f10fdc85c3e
f075293d0f439038d4f5126fb1150ae5262d320fbde2d4fdeec13376c17d7f75
cbb289eb1e45a0908053ae04fd1f2b3d62472c88e7328bd17d1ede3d7c18cc46
3088d3cfcca7f3e38d9e14b98598ca2c84d205a3e5732ecf33edd69e50837114
753a5bbd409f53cda69d2b82ae2c63aaf9f287e71053b58178a73514c5389d4a
cee1f509465102161e90abf9c1b7708b6d50bba09f3b1ad957944e9e02985964
7ca7e35eecbe2ed275779b2f081bfc442b2151782401c2c2103360419af107bd
0d1ff1b3c7027ff029a0eea96d92c1ebfa325ee5a50b17fe6bf924e51b6fd5cf
620faa9dd2cc382a1d058e415d90b9bc8a1b1043f4209ae3070d9d050426a3ab
89be686a83f8e5f18749d81270822d36ef14fabba57fd73702698b6ed40e0007
08e3c613734fed44b632573faeb40199188b8c2358be516e8f1c96aa76ee2d8f
fdfad795a2ca77be371c5960bd42e3fd2ca0bff6566cb00ccc00f53ec4bed475
8651004ffd8f8e5ae247cb55887b2c401c0f9918882650a75c9f1ba476a125a6
90c4bc47926c1b3e9aad7a0ba6acd6351be0a13d60203531310d558f82fe4427
f47751fccb6ae46a68fa0df980a29ce631c11824b07114e6b714b576a96c3860
96eaaa72564fa9ae5ce9fafc68ed3a12ec8e9e444522398bbdf1014fca7e038a
b34ee89d8ad8485ad7e4978c5c4d1ff103bdb90a211a2c6dba658b056c9c5347
b79b70221315cf1e528a6cef2c8fd1f07f7f2800d9d12ba83edb989ace864cb6
1998d1d89234393b480edd6796db4ba9b09e6676ed6dfacbf7785aec7d0e31fc
d40d7d7f17761597dd8e8e6715638972f4449b1135801f9ce8bc40566b01ccc4
367d8a186ad47fcd2dd1ff68464f7c55d7dd29e9fac3ee9f254ed4b3c1c518e3
b547ce1701f3ff58c81b353cce2c291da5f7c502c2e6f384c5866e36582fbd2d
8aedca10e88879936a874d63243d2a5d8c2c7b9b2cf4d9ce479e75a151039fe0
c45ce633d0a9340cd16c647fe8a715d1805e8596d77e0cd2e9cb34f0c3ff24f5
fee0328c07226c8925b4a1462b2850fe24323f5a144a554b25b67606a43cb8ee
385668334bf4dedf5f9848b4504022fedd14491d7fa358a8f321d4270bca8805
064419e5befa3a31a2a4659ae07ca99b8e4c664da22e7b30affa3370141672aa
2563abbe062daafe5d51b26e44cf04fcdfa094147ca22377c685c7f07b9570f9
cc641b32866f57183f56c67e091c80ec6f5d12125b39e9fb6d221c28ffdd0363
ab1166e9e9ac85c7db9d740dcfb744020f9c960471a27c31bf1f597095230cd8
f6b2f0c5eaa55574c32f8f98cfdabf81e47df2afa0fcb696fa6231abb494468d
b020f68c378c18e9ee5a080132446957157a840a82ddcd32f16824b09a28011d
eeb5cbb5511c0e3bbd5418965a28f93ef4bbd4bc01df4792eb1ef85e5e36ccfc
d6e7126be2f65523b42c47012cad4b61da36867592973cb0ef61424de25737ac
53a8104f00134176b105847b68d80aa6e99d243a4e146b286ee42ff9071ba6c3
19fd722ac6d88dc4d5908a4bae694fe7b989e9fa1b80c5279ba14feef3554c11
""".split())

_INGRESS_SHA256S: Final = i137._INGRESS_SHA256S + _INGRESS_EXTENSION
_LOGITS_SHA256S: Final = i137._LOGITS_SHA256S + _LOGITS_EXTENSION

I140_CAPACITY128_Q8_ORACLE: Final = I140Capacity128Q8Oracle(
    ORACLE_SCHEMA,
    contract.I140_CAPACITY128_TEXT_CASE.prompt_token_ids,
    contract.I140_CAPACITY128_TEXT_CASE.expected_generated_token_ids,
    contract.I140_CAPACITY128_TEXT_CASE.expected_generated_raw_byte_hex,
    contract.I140_CAPACITY128_TEXT_CASE.expected_text_deltas,
    contract.I140_CAPACITY128_TEXT_CASE.expected_generated_text,
    contract.I140_CAPACITY128_TEXT_CASE.transformer_step_count,
    _INGRESS_SHA256S,
    _LOGITS_SHA256S,
    33_920,
    128,
    15,
    38_656,
)

if (
    len(_INGRESS_EXTENSION) != 64
    or len(_LOGITS_EXTENSION) != 64
    or len(_INGRESS_SHA256S) != 128
    or len(_LOGITS_SHA256S) != 122
    or any(len(value) != 64 for value in _INGRESS_SHA256S)
    or any(len(value) != 64 for value in _LOGITS_SHA256S)
):
    raise ValueError("I140 frozen digest inventory drifted")


def verify_i140_source_seal() -> None:
    for logical, expected in SOURCE_SHA256S.items():
        path = REPO_ROOT / logical
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"I140 source path is not regular: {logical}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"I140 source seal drifted: {logical}")


def validate_i140_q8_oracle(
    prepared: object,
    tokenizer: object,
) -> I140Capacity128Q8Oracle:
    """Replay all 128 host-Q8 transformer steps before board admission."""
    from helion._compiler.qualcomm import resident_gpt2_text as text
    from test import qualcomm_e2e_m11_r0_canonical_prefix_board_driver as r0
    from test.qualcomm_e2e_m2_reference_runner import BoardFreeQ8ReferenceRunner

    verify_i140_source_seal()
    r0.verify_prepared_unchanged(prepared)
    receipt = prepared.prefix_result.asset_receipt
    if (
        receipt.model_state_sha256 != i137.MODEL_STATE_SHA256
        or receipt.manifest_sha256 != i137.MANIFEST_SHA256
        or receipt.binding_sha256 != i137.ASSET_BINDING_SHA256
        or receipt.quantization_contract_id != i137.Q8_CONTRACT_ID
    ):
        raise RuntimeError("I140 prepared Q8 asset identity drifted")
    if (
        type(tokenizer) is not text.PinnedLocalGPT2Tokenizer
        or tokenizer.seal != text.PINNED_GPT2_TOKENIZER_SEAL
        or tokenizer.seal.revision != TOKENIZER_REVISION
    ):
        raise RuntimeError("I140 tokenizer identity drifted")

    case = contract.I140_CAPACITY128_TEXT_CASE
    frozen = I140_CAPACITY128_Q8_ORACLE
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
        raise RuntimeError("I140 tokenizer replay drifted")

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
        raise RuntimeError("I140 Q8 oracle replay drifted")
    r0.verify_prepared_unchanged(prepared)
    return frozen


def replay_i140_q8_oracle() -> I140Capacity128Q8Oracle:
    from helion._compiler.qualcomm import resident_gpt2_text as text
    from test import qualcomm_e2e_m11_r0_canonical_prefix_board_driver as r0

    prepared = r0.rebuild_m10_prelock()
    tokenizer = text.load_pinned_local_gpt2_tokenizer(
        Path.home() / r0.SNAPSHOT_LOGICAL
    )
    return validate_i140_q8_oracle(prepared, tokenizer)


if __name__ == "__main__":
    replay_i140_q8_oracle()
