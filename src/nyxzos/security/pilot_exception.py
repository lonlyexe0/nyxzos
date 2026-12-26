"""Sahip istisnası 2026-12-26: yalnız dondurulmuş data/sft_pilot/{pilot_v1,pilot_v2}.jsonl (230 kayıt).

Genel model-taslak yasağı gevşetilmez: her muaf kayıt hem kimliği (`pilot_id`) hem de
kanonik `messages` SHA-256 özetiyle sabitlenmiştir. Kimlik taklidi (farklı metinle `pilot-001`)
veya yeni `model-taslak` kayıtları kesin olarak reddedilir.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

OWNER_PILOT_EXCEPTION_LABEL = "sahip istisnası 2026-12-26"
OWNER_PILOT_EXCEPTION_DATE = "2026-12-26"
OWNER_PILOT_EXCEPTION_BATCHES: tuple[str, ...] = ("pilot_v1", "pilot_v2")
OWNER_PILOT_EXCEPTION_FILE_SHA256: dict[str, str] = {
    "pilot_v1.jsonl": "fdfcf88014ec89c24ef81c0582481718dd224a43670b21c1fc8a8bd290a95b24",
    "pilot_v2.jsonl": "0d1935b1ad3b95dd001d4cb4065407f5d49935cf23cbda8385e326ad15f1dd2a"
}

# 230 dondurulmuş pilot kaydı: pilot_id -> (pilot_batch, canonical_messages_sha256)
OWNER_PILOT_EXCEPTION_RECORDS: dict[str, tuple[str, str]] = {
    'pilot-001': ('pilot_v1', 'aa8417e93aa08695c1d2bc9fb4d72d6066f23e3ab4c86e0c2e411eed37299227'),
    'pilot-002': ('pilot_v1', 'a0545209fbc01e7c0dfe946d425d5aa4debd3c9ed050d15140e740544434a809'),
    'pilot-003': ('pilot_v1', 'ca936708b34a4754db7518ca16c8c14aad4324051accd5c8967b6b3242995ffa'),
    'pilot-004': ('pilot_v1', '7d1f29c73bfd33108a95997d4c01125802e14f666c1d15da46bc5247e0788695'),
    'pilot-005': ('pilot_v1', '00d7c017fb46d76751cd67f898572f757b6dc7d1ccc1090cfbf3cdfa7e775c29'),
    'pilot-006': ('pilot_v1', '8154f80c2b6fa6b6e9ca6d73f6f664160c9e314ff4bd26445a3f4bad947c8ef0'),
    'pilot-007': ('pilot_v1', 'f158a0662bf62f4daa187c0dff0fe9c1a48d7a0dd9af5db262fe5b655f54bf88'),
    'pilot-008': ('pilot_v1', 'c8166f7f7e582aef528a7c6d1c798e8abc2f75910a05fa2de63001bade9e96ab'),
    'pilot-009': ('pilot_v1', 'f6f7a920d6ca473b0c012c6f3497243d6a02947189df8e8ffbbae6db7103f612'),
    'pilot-010': ('pilot_v1', 'a9fd1dcd618412e1d4e3e7eb3ca1d9607acc2b88876984279bdfc29aedfeccdf'),
    'pilot-011': ('pilot_v1', '7d27a90df4eec5f8962821991dddbe2de6ebdd824e7db1f6f380be2f0dd29999'),
    'pilot-012': ('pilot_v1', '3b2bb21480994bf6880724bc6c570902b7ee867e1b3d7da0a03c87feec4226f1'),
    'pilot-013': ('pilot_v1', 'd822e4b927cd1ae98c49bc7c6ac5a481c93a143b2c3f39ecf4c7e03521651186'),
    'pilot-014': ('pilot_v1', '785db304914079f3431040387cad0c89ba2574537a4efb855ba7db24c6cad6e5'),
    'pilot-015': ('pilot_v1', '1fe67bedde550a17e9f25fb867e09e2397ca45e4094984212cc289a48ff3b395'),
    'pilot-016': ('pilot_v1', '6623200dd5bf27528db967bfc971dec610f3a9b52ccb520528d972f6512491d6'),
    'pilot-017': ('pilot_v1', 'a2b3792b7a44d212150f69b0295f909d118883f6ed2bc02eb0650dddc59eca1f'),
    'pilot-018': ('pilot_v1', '06502ea5877c03fc7f83d7fc6da7d18f9988f0e33210818b151f254a4d4dc41c'),
    'pilot-019': ('pilot_v1', '02d491e006110618e7be1d0af6f313e795640e9757a46bafcc1288f8914a9c1b'),
    'pilot-020': ('pilot_v1', '4bbbed6ff379d9b45af431330f140cfd1c6d7b8145d354043a658c1c633c9483'),
    'pilot-021': ('pilot_v1', 'f53f3ef039ace737ed5defe4900829f95fc9d1248f723fd4d10db3bb8f1226bc'),
    'pilot-022': ('pilot_v1', '309f2b832de12ee2979d295980a5d394594deff106c8d250c4bfe9bb7dacd0bc'),
    'pilot-023': ('pilot_v1', '59f4871f02c49f0d9ef090be3873a64376267d3ff3d50a7f18997bac0f24311b'),
    'pilot-024': ('pilot_v1', '61c9cde24fd0eacd80e3912f8f89252310e8df9aa68cf11240dc276ade050dd3'),
    'pilot-025': ('pilot_v1', 'c7ba857bb4fb2c76b45f4d87821bd0e096656af6c3acd0cec31665777cf370f8'),
    'pilot-026': ('pilot_v1', '74c535573f7de1f23f31ffcd4a70bbb6c6adabf98430e48df69ba75bbb47b88d'),
    'pilot-027': ('pilot_v1', 'd299134acc9cde2d436a66c6fd6e5d07a17e281b8711ff687c558c198be8ceec'),
    'pilot-028': ('pilot_v1', '15d709fa12c191686aae44272a78cfe304000f15ac061d608e669199469ba4a5'),
    'pilot-029': ('pilot_v1', '52918d4b22a605cd1ae7a5fe03564bd94803591907bd73ec9828daddb79f9674'),
    'pilot-030': ('pilot_v1', '1ca674c22dcd723c07653994ac4c50c19cf83e0a7f24dc93a502dba76a39ce20'),
    'pilot-v2-gundelik-01': ('pilot_v2', 'bc84c215f4763a15e5fc9de3ab506bfb16bace6619dac1f5944386ec500d3736'),
    'pilot-v2-gundelik-02': ('pilot_v2', '6ff8325f8d77721328a1a10e658164afe846fbbf441c65a5bd901705124ddda7'),
    'pilot-v2-gundelik-03': ('pilot_v2', '84d0f9f7840b5f6972ab9cf96366f96a8be50ab450297c337d6c806ec618b986'),
    'pilot-v2-gundelik-04': ('pilot_v2', 'c30a25eba4ce6a3d9cab3419172463409b2259816e305a00287a70ce6124f81c'),
    'pilot-v2-gundelik-05': ('pilot_v2', '681ebfba8d6f7bf3cf286e526843ae7a0951b41088fb609e59c078d081adcea8'),
    'pilot-v2-gundelik-06': ('pilot_v2', 'ee6dfedd5a637c83723ca25da0ebc719be9bac236822ffa2c55dd13824ab3e0d'),
    'pilot-v2-gundelik-07': ('pilot_v2', 'c4102fea818ad9788550209441ffed7b0cd3614ecab71e61444e4c73f2fb31c3'),
    'pilot-v2-gundelik-08': ('pilot_v2', '8053a28ebc794b7d376259c1340516d59811f07ee34f0ed36be58c321b57ed33'),
    'pilot-v2-gundelik-09': ('pilot_v2', 'c06be1a60c2b07f96148a0207158462042ac0ec688db3832045de476df1fe0dc'),
    'pilot-v2-gundelik-10': ('pilot_v2', 'a9de978e7aa19ca86845db07e8a573c407071b3f4a4c705c8e96817ec7aa3cdf'),
    'pilot-v2-gundelik-11': ('pilot_v2', '239f67a165977d8904c529d729653a5a23a985b3cb0a95df7981f824db4c7d96'),
    'pilot-v2-gundelik-12': ('pilot_v2', '8689996a00682735e5732c30722184c3995cfb35fe39a403ecbebf9a1f309dfd'),
    'pilot-v2-gundelik-13': ('pilot_v2', 'f1835aa6b9fac953fc05754545998f2a9e5cd6010444bfc2cdd80fec6e688753'),
    'pilot-v2-gundelik-14': ('pilot_v2', 'a8dcbde2f303c01b1bbcb5c574ac2078bcc4e43cee3b23c8b6e051ed9f3d997b'),
    'pilot-v2-gundelik-15': ('pilot_v2', '04b6d18c4a15d92c174ec25a89ba3c97c2cff2c4f1f61ff37f3898b02fab551e'),
    'pilot-v2-gundelik-16': ('pilot_v2', '1c0a49c81ee732f3def261b48c6a6324a038bae38a9ee79759f169855a4815a6'),
    'pilot-v2-gundelik-17': ('pilot_v2', 'e8381c8fe6354c9384e284ef6df4c8c47641cdc3aaedddb7e2335a67893c185f'),
    'pilot-v2-gundelik-18': ('pilot_v2', '6d0f0c5d9acccf33eae0080834a4117e88aa323995cf8cf7ab510336bf7ade16'),
    'pilot-v2-gundelik-19': ('pilot_v2', 'e781a67caff560133ba88e07ea74dc209c5bba5063b752127d3470cce928ca4f'),
    'pilot-v2-gundelik-20': ('pilot_v2', '496f88a1b0223ce3bd7c7a92e94f9749e521da89c8a5bf44f8760d1bcc036373'),
    'pilot-v2-soru-cevap-01': ('pilot_v2', 'd0527288e4b1105b1ed6e97c11fb8e75e329b2de18fb0baae3a10e8cadf3ce94'),
    'pilot-v2-soru-cevap-02': ('pilot_v2', '9e7687c615e0017330fd5ff4fccae5c6129ed37b76b08cd59d7d18d2dcc1227f'),
    'pilot-v2-soru-cevap-03': ('pilot_v2', 'a72565d8b89974ae48da9ec89ef6a35d2ccc8232d2b4626594b6b08afb6a501c'),
    'pilot-v2-soru-cevap-04': ('pilot_v2', '245d258563dacfc7669671f06f54f13d05bd9d3c76469c380bb5d5b9e1bb4d21'),
    'pilot-v2-soru-cevap-05': ('pilot_v2', 'c38193e1dc1cb7d0c272a72118226c0baa1635cea42955a3485ab9255be36f70'),
    'pilot-v2-soru-cevap-06': ('pilot_v2', '917ab04e53562e5691497f37a033da9f104a36d6a90863d815a6b52ed98aff70'),
    'pilot-v2-soru-cevap-07': ('pilot_v2', 'ee38f879ba2c884150514b0e4989f0352eba58d03db1a3b748704306bb10947a'),
    'pilot-v2-soru-cevap-08': ('pilot_v2', 'c39b9638476452f647b2deca9a49d4c1cee714d06a02057fa7a2e4b2a0c0aba4'),
    'pilot-v2-soru-cevap-09': ('pilot_v2', 'c04c942dafa5b989bcfc7568f5a7757d8ef22ec92384ead967695d5627bd2fe7'),
    'pilot-v2-soru-cevap-10': ('pilot_v2', 'a45233b347cb8551e79bbd1fcbcee0e67a95bae3eb2499a431ca10a7e69cea66'),
    'pilot-v2-soru-cevap-11': ('pilot_v2', 'fc85279ef839edd0761698726d399410e1024027b26bc1d5bea7343e47905427'),
    'pilot-v2-soru-cevap-12': ('pilot_v2', 'aea2e1b3ec3ba552b415b1e2feb4dfe1cae9a2383486803cea27c1032c288042'),
    'pilot-v2-soru-cevap-13': ('pilot_v2', 'a94e6cd09f17cb6215fe8560a6c7311fe638a38fccd387f4a7c140d43cd5a823'),
    'pilot-v2-soru-cevap-14': ('pilot_v2', '4a52c3a740802a1780fede4169594d84b61e882e7da583990d4cca3369ef94af'),
    'pilot-v2-soru-cevap-15': ('pilot_v2', 'a0d9baec814df26f829cb196b69687562effcbc4c727005685d5f8952eeb5c1f'),
    'pilot-v2-soru-cevap-16': ('pilot_v2', 'fd2dd597dfa6ee1312628cd1305b736f9a6b3d6ca4dbcc88346e2c1609b144bc'),
    'pilot-v2-soru-cevap-17': ('pilot_v2', '541cd2cef56f80f1d4369083b156e5ee21edaecd8182bd5031d2a1b4b441bb89'),
    'pilot-v2-soru-cevap-18': ('pilot_v2', '4f528f46cedd67d1670bcde064825a6267a2227ab045e1945d7b14c4763b4a06'),
    'pilot-v2-soru-cevap-19': ('pilot_v2', '662a715a37013f9f863ce075187fb552f6fa1968e526af58e93a295e60da7b57'),
    'pilot-v2-soru-cevap-20': ('pilot_v2', 'f47a8f31cc43556eae7d26654ac413a4dd9775eae94ecb2fb7db7924c1ac7232'),
    'pilot-v2-mantik-01': ('pilot_v2', '8d3090468eb4fcb12a6136338f9f810f86835b7963821ad4247dd0d76e67ee97'),
    'pilot-v2-mantik-02': ('pilot_v2', '46ab6997952ffc1071d20fd7f5441c2f6ae4c6dfc5237926d1557dff06f2b45b'),
    'pilot-v2-mantik-03': ('pilot_v2', '52cee67041c4bac2397d01f943c5aebeb5559a632162a530aa291a239d50c3b1'),
    'pilot-v2-mantik-04': ('pilot_v2', '80200d9969e1eaa268e1ef20898e753843d8f792fd7f94bfc36cc10c54960357'),
    'pilot-v2-mantik-05': ('pilot_v2', '860e6a0cb10cefac5204c2926e72492e09836e7f0bf58c8844899615942e157d'),
    'pilot-v2-mantik-06': ('pilot_v2', '1f8841ea17e97367121cbcc2fb506111755be4f61d6f943f8a1c8a9362b8225f'),
    'pilot-v2-mantik-07': ('pilot_v2', 'b8b9cd50f8e80d1c919ca1602f489be16b9d693a8ed590ed3e73b81d714c2c75'),
    'pilot-v2-mantik-08': ('pilot_v2', '434badd3ff34a68a06842284dfbfacbfde15aef6abbfadb258352c4bf78ef1ac'),
    'pilot-v2-mantik-09': ('pilot_v2', '4476c3b0b6b0d2f3b741cf13c5c4d5c9a326812f59f7a8990eb25080b562f18a'),
    'pilot-v2-mantik-10': ('pilot_v2', 'd7dedfce989310d850b6ab62ae94d2f89135f8c7e2aa4f696705d140683cb455'),
    'pilot-v2-mantik-11': ('pilot_v2', 'd474a4affb4efd5381e5c4063f4a35910644aadfde0a244d05f6b8ee842bf7c6'),
    'pilot-v2-mantik-12': ('pilot_v2', '7b3ed285a3eba637760b5ddb313148693c82f43dd0a59ba524bc7b03cc264599'),
    'pilot-v2-mantik-13': ('pilot_v2', 'b41610715e4c09beeb461aa94b312c9f29fddb22236996bf371909c36eb846dd'),
    'pilot-v2-mantik-14': ('pilot_v2', 'd6ff84ba990e8d7648671a577f206934124ca36581c2e7c8bf55bcf39cb4f6b3'),
    'pilot-v2-mantik-15': ('pilot_v2', 'e50ed5fe554aa59d9fd82be868fadefc3c39c07c58e9f4ee4836328cd8f91e83'),
    'pilot-v2-mantik-16': ('pilot_v2', '20371f4b2d6994cd4f7d64096c264df19569541dc0f30868cab6f898fe9de152'),
    'pilot-v2-mantik-17': ('pilot_v2', '7d12db339993f5d3a2bf9ea65e6fc754231ce2d89972e8335ffb590b798401b7'),
    'pilot-v2-mantik-18': ('pilot_v2', '9d9182ca66b0cbe784f037e9a6779528d981c184e96aacebcbed88bee2feda21'),
    'pilot-v2-mantik-19': ('pilot_v2', '0b4fbb7c97c752b5aacff1f0784f35c290edfc375853453be0c7950b3f8f3bb4'),
    'pilot-v2-mantik-20': ('pilot_v2', 'cd6a7c29c6de703c22c3ea93d0f78f49e995995184ed229401af0c86249e3a14'),
    'pilot-v2-matematik-aciklama-01': ('pilot_v2', '4f52227a04e8c0ed3a9c8b65610cbd9a8f5b3a01b02db86106c2c1b3b8ae54cf'),
    'pilot-v2-matematik-aciklama-02': ('pilot_v2', '5dd43d855097aa5c5549ec719d94e100ec80ab35bf0bd67ec0eb392f159d64cb'),
    'pilot-v2-matematik-aciklama-03': ('pilot_v2', '6ceaa2fe611ca3e3403ac62a6c131cae16118c19e78f4c7d6c0a5f636f7b6a16'),
    'pilot-v2-matematik-aciklama-04': ('pilot_v2', '2be44848b62eea4e5d0939cecb235cdf8c94a380877b42df6ef2cfc241f0c269'),
    'pilot-v2-matematik-aciklama-05': ('pilot_v2', '9e95fc63d4f8db03f25341dec5fb0caa37a51028199b8e89b8c72a036de41567'),
    'pilot-v2-matematik-aciklama-06': ('pilot_v2', '3795aa178e70277319adab7136bfb6ba6c48ede9ab22d8c8808f959aa4921768'),
    'pilot-v2-matematik-aciklama-07': ('pilot_v2', '0f29d16773315974a09ff57f2be27bd94a8fc3f81e16fd5d6fa11cc9e6f2ea5c'),
    'pilot-v2-matematik-aciklama-08': ('pilot_v2', '0cf932b4d7d38bb8531f4815842ad127ff184caf3f5d1e2499a16075d5385289'),
    'pilot-v2-matematik-aciklama-09': ('pilot_v2', '1c095c46880bee6c58e9978fd069dcd5ea6abda49ccd4cc583f1bc35a4225211'),
    'pilot-v2-matematik-aciklama-10': ('pilot_v2', '5ee4c6b5a9a941615dda29de329f748e022585621772162e30c591ed37ee4a2c'),
    'pilot-v2-matematik-aciklama-11': ('pilot_v2', '652a9850f9d65afbe300234b20a376f37491aa2e5b17833bdadc9be678d9517c'),
    'pilot-v2-matematik-aciklama-12': ('pilot_v2', 'f4afc7c4ce342d170695c3108fac3854235e54b498be818d110fcb27a9264a10'),
    'pilot-v2-matematik-aciklama-13': ('pilot_v2', 'fb5d52e9ca294e3fe9ba5dbe59db152df0765a4081e19bf121a104d1b25dc6a9'),
    'pilot-v2-matematik-aciklama-14': ('pilot_v2', '9a5be3a5132dc5778b6db24492ade9daaa063b0f016584e15742cc5be171e381'),
    'pilot-v2-matematik-aciklama-15': ('pilot_v2', '98f30d7763c4f8bf6115c71cc9d01198161f0475b0370b2b083018c82883145c'),
    'pilot-v2-matematik-aciklama-16': ('pilot_v2', 'df4ac7f8ccfe5af5fc03f5f8d26e1412763c20b2bf4193866de9daee13971d50'),
    'pilot-v2-matematik-aciklama-17': ('pilot_v2', 'a85ca07614c7c323735531cac47e2916d96332f91345b690f0a8be897afb130a'),
    'pilot-v2-matematik-aciklama-18': ('pilot_v2', 'd780b1f16ab6b5683eac1e07b77045fa37eb926b9618a21c83ef5f11d6c96e7e'),
    'pilot-v2-matematik-aciklama-19': ('pilot_v2', '54c5c0741dbe5c3bc69b28b9385363f64341aeeb122863500923e9d6bfa2301b'),
    'pilot-v2-matematik-aciklama-20': ('pilot_v2', '55d35a2d15985534c4afa15f4907eee8df4c318e058e142ac04bde63eadd8538'),
    'pilot-v2-cok-turlu-01': ('pilot_v2', '3644993099b7ed9610d604c40e42c9c546a991e5717481f7893e0b3ddefb3178'),
    'pilot-v2-cok-turlu-02': ('pilot_v2', '723a9f2e8bb0b3a227e5e668848888bff0e5baee831dfda5ef018f109933e2c2'),
    'pilot-v2-cok-turlu-03': ('pilot_v2', 'b3cb8ab8c8e6887d4b385185bc0c4db571f4be38cf4c47f5d12f992b6c05fcad'),
    'pilot-v2-cok-turlu-04': ('pilot_v2', '7f186c95612b0c0406b77a8f6ab87c4d4a073bd3df98f7bb7da5002fa4f45cbd'),
    'pilot-v2-cok-turlu-05': ('pilot_v2', '36b27d08c3ca56ba15a19aa6b3408827a615dad47a51fcdd4060227f42105fef'),
    'pilot-v2-cok-turlu-06': ('pilot_v2', '05ba2536c8c588a8dfbda61e9d18c841bd157c0cd6ddddb1eb8e8add7aafb19f'),
    'pilot-v2-cok-turlu-07': ('pilot_v2', '9e461d77bf645f845b8d49c66f32bbfb5d4cb0cd988227330557e5afd1582a08'),
    'pilot-v2-cok-turlu-08': ('pilot_v2', '3e8c34c89bdd397176ad6635740ea5cce0c36b9523fc7f868aa8ff33d199a389'),
    'pilot-v2-cok-turlu-09': ('pilot_v2', '123b133b7e875443ff6a01d76f8895940c784237808b132a40891e7f9e75594d'),
    'pilot-v2-cok-turlu-10': ('pilot_v2', '62adc62667aa41052c0a8d9693b19dfc651b7f9783cf5b1541a2373d07717d9c'),
    'pilot-v2-cok-turlu-11': ('pilot_v2', '38a8851f71fce5daa0c33405624858e6745c5f5ace1c6340d5cc8b78c146bb3b'),
    'pilot-v2-cok-turlu-12': ('pilot_v2', '12f3f82a6ec08d1e85e5588df829d2f7e7661025838bffa87df2e00bddfd36a6'),
    'pilot-v2-cok-turlu-13': ('pilot_v2', 'a62436fd2cfb4c6c45545c6df031261fd130af322754ac72657a3986a4f1bba8'),
    'pilot-v2-cok-turlu-14': ('pilot_v2', '61c960d3518c4043b7b69cff4cf03b0077ee1510ba3376f3300c8cd220f5e7af'),
    'pilot-v2-cok-turlu-15': ('pilot_v2', '2181951759c90c77dadfac3d85509bd153d5544710dee34592554c20a3c3824a'),
    'pilot-v2-cok-turlu-16': ('pilot_v2', 'fcba7f6113731b2b65cef29a086b93eba9f270f6b57762b5a51c888cde19f2af'),
    'pilot-v2-cok-turlu-17': ('pilot_v2', '570e28a1f3f3433c1c383c8e0b4b0f16b3458109560683acfa4b6b9fb9f400ac'),
    'pilot-v2-cok-turlu-18': ('pilot_v2', 'da261821dc0f7a077940c45395744e7fa606bafff431a9bf95f6039edffd8664'),
    'pilot-v2-cok-turlu-19': ('pilot_v2', 'f4b8a62e1709e77daa86c6869e96b1adf040004cda951b07d767d7d8477ed8a3'),
    'pilot-v2-cok-turlu-20': ('pilot_v2', 'c0ca145c4541e68a1e9216c542c274e857c88b904fb1395907c2edcd245e7788'),
    'pilot-v2-talimat-01': ('pilot_v2', 'c3e5a8ca9a97033b9bdfd4fb0ba4e0ae0cdd6a37615ca2ceade2e50a913fffd5'),
    'pilot-v2-talimat-02': ('pilot_v2', '9f4bc1bf41cc3204092d9332f45623d268cb2f8ce34ef25608cd84a2ab115911'),
    'pilot-v2-talimat-03': ('pilot_v2', 'a516338a9e5f03351746ceb1a147d8954127981c613cdcd1ad97574ff13ea24e'),
    'pilot-v2-talimat-04': ('pilot_v2', '4990856c286abd9e5ea6b19c5d92861ecf65c6f175f9237105af034b0978f916'),
    'pilot-v2-talimat-05': ('pilot_v2', 'd06d40067a06191789758ab797a047ec5b9d75d4b4880b083c2493fd44cff27e'),
    'pilot-v2-talimat-06': ('pilot_v2', '0bd9969e441adb3454b06c969ed30400970f65c49993296d3e61a1340c4ef6a1'),
    'pilot-v2-talimat-07': ('pilot_v2', 'afb6ac2d543e91a73a76a33c7a0f9bfde4f1aca80c538c75e87482e161d1961e'),
    'pilot-v2-talimat-08': ('pilot_v2', '09b8052fc2e8c2a32f95268a28ded43d2044be2c4768456e1ccd6170c2dbcb23'),
    'pilot-v2-talimat-09': ('pilot_v2', '01514d8672c27657ffb66c0d4e2e0f4d88d9bf8ef51405509e2870c706f61aa7'),
    'pilot-v2-talimat-10': ('pilot_v2', '816c8ee7e66f083df832eaf47e65b2d12b4b96ebf8e29a3a890eaabed70ee413'),
    'pilot-v2-talimat-11': ('pilot_v2', '3cf0933be20ab4bf316ff3b7faecef3dd0d808880d90f291aa50f4329e6c9a42'),
    'pilot-v2-talimat-12': ('pilot_v2', 'd0a4d276de5b6400cc937c225400a8a72c8e147936f64cf983fabe2253fef2a3'),
    'pilot-v2-talimat-13': ('pilot_v2', '41421cb4a51cdf2f525f16c84b0cf616c6c1c4b4aa3089518e5413ccdf4b994b'),
    'pilot-v2-talimat-14': ('pilot_v2', '24eceea1c04556ee92172ef9da7732f41a8990965cc51ab5461c2fedff2e2a7e'),
    'pilot-v2-talimat-15': ('pilot_v2', '7ca6b97e6e6537941da3771d1501a5435d9c56e55efbdc1f83e147f8f7f96b49'),
    'pilot-v2-talimat-16': ('pilot_v2', 'a7e57eab67c732eb0bb828ebc95e3e20b0dcd8a141b9ae603a2f8c6db96b0139'),
    'pilot-v2-talimat-17': ('pilot_v2', 'f118a09acaf1a79b25977553f1be3156bd1fef0c1524bef86e1ba496a484f8c9'),
    'pilot-v2-talimat-18': ('pilot_v2', 'cd71f13c0f6913072b74f3282caa90747b6c1a2b1a6939b146a78db1252f255b'),
    'pilot-v2-talimat-19': ('pilot_v2', 'a98468c6dd6401e51b03172f7f571d1194db1406cf183b54990e19fd2a7d5a5b'),
    'pilot-v2-talimat-20': ('pilot_v2', '7045805e029804c9e51bb6d39384ff408a9449a23037a8e61b3ef186616f17d2'),
    'pilot-v2-hata-duzeltme-01': ('pilot_v2', '62998c42003e78c0c4201556eece6c80aaa8a59424d137d1ee3935a34cae9d56'),
    'pilot-v2-hata-duzeltme-02': ('pilot_v2', '788d0fbf987d4f89edbc085cea5cabc2572785bb78016366dacca8331113e4e0'),
    'pilot-v2-hata-duzeltme-03': ('pilot_v2', '5ce3b6f8227f94fd4a3bd3a68354c3a329f033affed5eadee8a69a5f402460b8'),
    'pilot-v2-hata-duzeltme-04': ('pilot_v2', '7f79deb8cde43c314081af250a2fff6197bba9f137c2e269e83fff7bdc77b2ef'),
    'pilot-v2-hata-duzeltme-05': ('pilot_v2', 'ea0e58f8e26e557ef26673b349be93b138e735f0910e17e70533899a57585826'),
    'pilot-v2-hata-duzeltme-06': ('pilot_v2', 'e02b174cc02b45d2fbd381a17ebf8b5b3d9c844e0a8f1a0a1d8feca7a19df67c'),
    'pilot-v2-hata-duzeltme-07': ('pilot_v2', '52e0509dcb7e87d8212d3e99631909187ba79ee36402ea78c2a1a93534578609'),
    'pilot-v2-hata-duzeltme-08': ('pilot_v2', '8398c156279172ba0c4ac73ec8b991028e5eec9627fff776c43f6540469e2532'),
    'pilot-v2-hata-duzeltme-09': ('pilot_v2', '2e0d70a3767ef92f25901ef9118999b5a99a5e6f6c064f827b01fa0102cad9e1'),
    'pilot-v2-hata-duzeltme-10': ('pilot_v2', 'ec9416f7b105b47dde8caa319c00600077ad4778ad47091a3cce8445e024a30a'),
    'pilot-v2-hata-duzeltme-11': ('pilot_v2', 'a1ac44bfa8d242d82e33d19c4724b84aa21fbea056bc1fb7d004e7e0a96bb927'),
    'pilot-v2-hata-duzeltme-12': ('pilot_v2', '80fb52feada610789117dd06e8bcce8ae38c5b72ff0e50cf4aa4e460db968139'),
    'pilot-v2-hata-duzeltme-13': ('pilot_v2', '80666a485cf5eee0ab5607c73ffe904bc5e1a8387753a155d0874f919a2ad713'),
    'pilot-v2-hata-duzeltme-14': ('pilot_v2', '5c54a16ffa0a2955d2f933a8c40b639640f94e51e076842d3b31b7a33c251907'),
    'pilot-v2-hata-duzeltme-15': ('pilot_v2', '8f0ac2fb524537329c6b77471944443cac96c821d3d694abfa5f260ef9ff713d'),
    'pilot-v2-hata-duzeltme-16': ('pilot_v2', '35e9bd88cad807f6c947742aae7fbdce3db354afa668b497b49dcc8464d5af99'),
    'pilot-v2-hata-duzeltme-17': ('pilot_v2', 'ee10e5d842304e33a1d0df1cc0d6f5b558b5d1c7a958fe4c6a9e6252c540f833'),
    'pilot-v2-hata-duzeltme-18': ('pilot_v2', 'd484126659fcd929b3104fa0a6963d30892dd9702a14fa4f03e040f984c46df5'),
    'pilot-v2-hata-duzeltme-19': ('pilot_v2', 'a7e7dc5c03fb9e3b8ded1343a2f25b28ee5e2fabbf37d1a1f8805292d1c05a03'),
    'pilot-v2-hata-duzeltme-20': ('pilot_v2', '5fa652f9ccbd20cb80ea65234d241dd5c091d80d06d1ac50f381eafcb71b80d2'),
    'pilot-v2-belirsizlik-01': ('pilot_v2', 'cb9f6df971f2eea94e347de5a6157eb1d0ca412692b6d9a538d3f5002b17dd89'),
    'pilot-v2-belirsizlik-02': ('pilot_v2', 'c664fe0d92f053a6755bb3d82406038e2cbf8721e44710f24e5a00c1edabaaf6'),
    'pilot-v2-belirsizlik-03': ('pilot_v2', '4cc2011031253061fc35cbde422cf2b34ce4179ec01d9433fbfae4d333c5aae6'),
    'pilot-v2-belirsizlik-04': ('pilot_v2', 'd39b205de037d7b1e408c01a63456619d7559d24170a0e9943117230eafbc439'),
    'pilot-v2-belirsizlik-05': ('pilot_v2', '194c0896585d8c9feaf8e10579dc7bcbc42738ed4c197e42734ba48001785545'),
    'pilot-v2-belirsizlik-06': ('pilot_v2', '59a18032b7dc247decc9b811d9643564e0e18d6aade016daed0fb596e8029ee3'),
    'pilot-v2-belirsizlik-07': ('pilot_v2', 'c338e853445b5ca19a4e54a79dca71e928b5ee75db55ff9f17bd3954560f8cb9'),
    'pilot-v2-belirsizlik-08': ('pilot_v2', '5d8d6fec1d0e2ba65ea01e61429a4a0c0817aec059177e1a64b229cbf1be9c7e'),
    'pilot-v2-belirsizlik-09': ('pilot_v2', '0a685fbdf96b4a1ac96deb7a3e6e06c11b69319f48bfd4a76f3fff99c26e985f'),
    'pilot-v2-belirsizlik-10': ('pilot_v2', '5035e669941ca5237fb42b3e1cf449a00aad56b9a8d62674a5d311d135d58d2a'),
    'pilot-v2-belirsizlik-11': ('pilot_v2', '683547032f95b7a7783b026d4838653af0b551457b9f034a9283e48e1167cbfc'),
    'pilot-v2-belirsizlik-12': ('pilot_v2', 'df01e911ca6db6c665821fbd1e7384030f984257b8ddb6844ce87df3280a711f'),
    'pilot-v2-belirsizlik-13': ('pilot_v2', '862fcee163034dfc67c6585b3411954c7eeb2e459a7137c06cfbab70459d8ab6'),
    'pilot-v2-belirsizlik-14': ('pilot_v2', '9d18ff3876723d641ad34e889e584c7fafea05fa580bacb46336323e7c681f5d'),
    'pilot-v2-belirsizlik-15': ('pilot_v2', 'f62138906c7435e90f4850cbae3d7f27a911cb0d3163882f3a55ed0a2d74d978'),
    'pilot-v2-belirsizlik-16': ('pilot_v2', 'c49a24e5368fbf935741e506787707acec7daf21a6389245d258e8aa04a26c6d'),
    'pilot-v2-belirsizlik-17': ('pilot_v2', 'e9d527b253d50260019d82513d290203f4231bccd0de8563592968f18a18a90a'),
    'pilot-v2-belirsizlik-18': ('pilot_v2', '3f13a0debe426b9ec32a52ab7663b150670ef88734f80773c3656473b3013ca0'),
    'pilot-v2-belirsizlik-19': ('pilot_v2', 'd76d6fe3d28e71410f064a473d6de3a27cfadce1f2d4b20031a0c4e038494d74'),
    'pilot-v2-belirsizlik-20': ('pilot_v2', 'b092acec5a24d86ca0f84107066896cf4240195e202de6e624f61f91885c8349'),
    'pilot-v2-baglam-hatirlama-01': ('pilot_v2', '97b1eb2ce3b1039ed453678e35190a9e719665013cd9081ddf7443d520531516'),
    'pilot-v2-baglam-hatirlama-02': ('pilot_v2', '90e01fbf6832c6e9cdc25caa6021a9030c1011079ef667188a66456dbd727722'),
    'pilot-v2-baglam-hatirlama-03': ('pilot_v2', '63d4871198bda8b82063a2cac1cd9a5df1e27b810f3c6c68dab8fb7523179a10'),
    'pilot-v2-baglam-hatirlama-04': ('pilot_v2', '860ae2cb0558e19dd084581a5117f7458c183e2de3348964c80d7cb0a692e469'),
    'pilot-v2-baglam-hatirlama-05': ('pilot_v2', '172f271dedcd33196381285d127b30352939f87da29d757673fa4fafcb226188'),
    'pilot-v2-baglam-hatirlama-06': ('pilot_v2', '23618b48398f899a1c36acc557d5185b53a7290c43d742ebc2237abaa1cefcb5'),
    'pilot-v2-baglam-hatirlama-07': ('pilot_v2', '364cf9557298bfdc9a0ea7802a6a69b9ff343885739fee27a0e9e3d926045b85'),
    'pilot-v2-baglam-hatirlama-08': ('pilot_v2', '1da4be20bcfd64f895fcf8c21ef092d0caf2333ec8dac85fcfdf6e27ab3773d9'),
    'pilot-v2-baglam-hatirlama-09': ('pilot_v2', '6cdeb0c20e37601fc5b2ea4843cfea0e3aa5edc258473896da5b88033eef4207'),
    'pilot-v2-baglam-hatirlama-10': ('pilot_v2', '3d94c518224b401ab5a64715348c30aebd988b4526b54e95d1b5968634b288ca'),
    'pilot-v2-baglam-hatirlama-11': ('pilot_v2', '9d31366ac7b95434e2a7dcb776b92843efbe928d3989b7e6c82b9cea77f2d65d'),
    'pilot-v2-baglam-hatirlama-12': ('pilot_v2', '16630f42982f82f3c6af5f99d3ceebbac53ec5101f1b9f826c18bfe63b02ac7a'),
    'pilot-v2-baglam-hatirlama-13': ('pilot_v2', 'a49404d38643163d6254bf9cbed93ff834736f81af5d56ec396276f8784a54ab'),
    'pilot-v2-baglam-hatirlama-14': ('pilot_v2', 'c993f1a99beffd6a89dd80067cee6587654a3ae7cc7eca855d2fa9b1436b4253'),
    'pilot-v2-baglam-hatirlama-15': ('pilot_v2', 'f9fa396dbab2a7a522f47c26d3eab296ab9c7b21e696269680b4248effe00e01'),
    'pilot-v2-baglam-hatirlama-16': ('pilot_v2', '9f3f3c051d8ea26b43cd72b9548a3a5407df698d2cb9e136212785c938191ed8'),
    'pilot-v2-baglam-hatirlama-17': ('pilot_v2', '82eb6f5e637951672ce832c4ae4f8b3d02c835598bb32d341152a3ea3aba9967'),
    'pilot-v2-baglam-hatirlama-18': ('pilot_v2', '9f8acab736e3927185d4f4321dca476a505673831497eb8c5c780efdddae68b4'),
    'pilot-v2-baglam-hatirlama-19': ('pilot_v2', '9e57e81e2181171fff866c3edd8a59cad9b3c2c1f596cf40bf256eb6d3ad45c5'),
    'pilot-v2-baglam-hatirlama-20': ('pilot_v2', 'd30cb4bc678e25efe05d753e6746e3b117701f830411e318f847fa69877177ee'),
    'pilot-v2-deyim-01': ('pilot_v2', '930f93169f43b640d3b49c201f837b8f3c834b7982d831287403f5d3c933c11e'),
    'pilot-v2-deyim-02': ('pilot_v2', 'aacc166fabdfa94f0d1577546f856ab974a66f641cc699273f43ca33ef4fcc1d'),
    'pilot-v2-deyim-03': ('pilot_v2', '0d9a79bfa5efb6021a17fcf1afbff2aeaf249d15169015a8e67c1b0f25a9aef4'),
    'pilot-v2-deyim-04': ('pilot_v2', '8f922120ca213ba7624a0ceef40e7a2c81681cb04e854614523aa8d67e86abe4'),
    'pilot-v2-deyim-05': ('pilot_v2', '550f110c18fa753dd40a168d8a1129f9c88d294c67fc6a03519b51a147fe91b3'),
    'pilot-v2-deyim-06': ('pilot_v2', '8059a4795bb0356dad2312ca542191f96617789f8e01945a6eb90f575331a5ed'),
    'pilot-v2-deyim-07': ('pilot_v2', '681da381cbd4186ce07cb9d1e10165114f0615c039fb20df77c055a3a03684e9'),
    'pilot-v2-deyim-08': ('pilot_v2', '43c8b2a81bb3bcfa257761dd0f1f640bf75a1fab3838d56b14e898cfa4b450d6'),
    'pilot-v2-deyim-09': ('pilot_v2', '76acee02d4f637a57d0ef25d33a10d5619a6d946a74b5846f6c8ce733d34940d'),
    'pilot-v2-deyim-10': ('pilot_v2', 'ffb0ecfa40116408b98ebfe20179c4968e6f3b0fbbd9ab95a2b7461da019c56c'),
    'pilot-v2-deyim-11': ('pilot_v2', '5300658e63bf28945d199ae6e9619a1d47d96488882b54bb847f90df9eadbe18'),
    'pilot-v2-deyim-12': ('pilot_v2', '11674aa3a190dcc02eddda8e3a41fe61eba0cdf8150eb6c3ca83241d2725d9a2'),
    'pilot-v2-deyim-13': ('pilot_v2', '0bcf183da3a6a1b7d83de256a751cb4f8fc7637ea60ad5463e28d1f7a6016cff'),
    'pilot-v2-deyim-14': ('pilot_v2', '8638a2f29989da6b21e6457a8d15a82e9c03649d88e3d9c6d737586c40296461'),
    'pilot-v2-deyim-15': ('pilot_v2', 'c058050f168c240aebf55aef2dda6579f42abcd888dc8db9fc2134f444cef992'),
    'pilot-v2-deyim-16': ('pilot_v2', '75435911a977fb61ed85273a9dc764ae4ff459e9d381474388cea91213e0c091'),
    'pilot-v2-deyim-17': ('pilot_v2', '16fd37c1b7b3b7758e800abbac4966c6bb69ba409f7bf3d1618a94d704a3c557'),
    'pilot-v2-deyim-18': ('pilot_v2', '19cbdfce46b37fc6c26fadfaedba7e2c14d5427b8b440dc3a68c41fed1b688cc'),
    'pilot-v2-deyim-19': ('pilot_v2', '4c45da13e3ba994019fafec17508f646a5b239c73bca22d8b9745ef81a897582'),
    'pilot-v2-deyim-20': ('pilot_v2', '8b10dc093561e69276a3216701ac79182d9dca0904f19512fc33b8580773e801'),
}

OWNER_PILOT_EXCEPTION_BY_MSG_SHA256: dict[str, tuple[str, str]] = {
    sha: (pid, batch) for pid, (batch, sha) in OWNER_PILOT_EXCEPTION_RECORDS.items()
}

_DISALLOWED_EXTRA_MODEL_FIELDS = ("authoring", "model_name", "teacher")


def canonical_messages_sha256(messages: Any) -> str:
    """Konuşma mesaj listesinin kanonik SHA-256 özetini döndürür."""
    if not isinstance(messages, list) or not messages:
        return ""
    norm = [
        {"role": str(m.get("role", "")), "content": str(m.get("content", ""))}
        for m in messages
        if isinstance(m, dict)
    ]
    if not norm:
        return ""
    payload = json.dumps(norm, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def match_owner_pilot_exception(rec: dict[str, Any]) -> dict[str, str] | None:
    """Kayıt 2026-12-26 sahip istisnası kapsamındaki 230 dondurulmuş pilot kaydından biriyse bilgisini döner."""
    yazar = str(rec.get("yazar_turu", "")).strip().casefold()
    if yazar != "model-taslak":
        return None
    origin = str(rec.get("origin", "")).strip().casefold()
    if origin and origin != "model-taslak":
        return None
    meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
    meta_origin = str(meta.get("origin", "")).strip().casefold()
    if meta_origin and meta_origin != "model-taslak":
        return None
    for fld in _DISALLOWED_EXTRA_MODEL_FIELDS:
        if str(rec.get(fld, "")).strip():
            return None
    if str(meta.get("authoring", "")).strip():
        return None

    msg_hash = canonical_messages_sha256(rec.get("messages"))
    if not msg_hash:
        return None

    raw_id = str(rec.get("id", "")).strip()
    if raw_id in OWNER_PILOT_EXCEPTION_RECORDS:
        batch_name, pinned_hash = OWNER_PILOT_EXCEPTION_RECORDS[raw_id]
        if msg_hash != pinned_hash:
            return None
        return {
            "label": OWNER_PILOT_EXCEPTION_LABEL,
            "pilot_id": raw_id,
            "batch": batch_name,
            "messages_sha256": msg_hash,
        }

    # Paketlenmiş (`sft_mix` / `sft-package`) satırlarda id `sft-<24-hex>` olarak yeniden yazılır;
    # dondurulmuş mesaj SHA-256 özeti birebir eşleşiyorsa aynı 230 pilot kaydı tanınır.
    if raw_id.startswith("sft-") and msg_hash in OWNER_PILOT_EXCEPTION_BY_MSG_SHA256:
        pilot_id, batch_name = OWNER_PILOT_EXCEPTION_BY_MSG_SHA256[msg_hash]
        return {
            "label": OWNER_PILOT_EXCEPTION_LABEL,
            "pilot_id": pilot_id,
            "batch": batch_name,
            "messages_sha256": msg_hash,
        }

    return None
