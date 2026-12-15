import base64
import unittest

from axel_prism import PrismTap


class TestEmbeddings(unittest.TestCase):
    def test_rows_are_lazy_and_replayed_for_new_subscribers(self):
        tap = PrismTap(model="fixture", layers=["GDN"], experts=2, top_k=1,
                       hidden_size=64, prompt_tokens=["a"], truth="SIMULATED LIVE")
        reads = []

        def read_row(i):
            reads.append(i)
            return bytes([i, 0x3F]) * 64

        tap.set_embedding_source(checkpoint="fixture", revision="v1", tensor="E",
                                 row_count=10, read_bf16=read_row, prompt_last_id=0)

        def delta(cursor=0, boot=""):
            return tap.build_delta(since=cursor, events_since=0, compact=True,
                                   states_hash="", boot_id=boot)[0]

        tap.push_token(token=1, token_id=2, routes=[[1]])
        self.assertEqual(reads, [])
        first = delta()
        self.assertEqual(first["promptLastId"], 0)
        self.assertEqual(set(first["embeddings"]["rows"]), {"0", "2"})
        self.assertEqual(base64.b64decode(first["embeddings"]["rows"]["2"]), bytes([2, 63]) * 64)
        tap.push_token(token=2, token_id=2, routes=[[0]])
        self.assertNotIn("embeddings", delta(1))
        tap.push_token(token=3, token_id=3, routes=[[0]])
        self.assertEqual(set(delta(2)["embeddings"]["rows"]), {"3"})
        self.assertEqual(set(delta(3, "previous-boot")["embeddings"]["rows"]), {"0", "2", "3"})
        self.assertEqual(reads, [0, 2, 3])
