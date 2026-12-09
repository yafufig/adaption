"""Technical rerun wrapper for the last R|glm-5.2 calls: identical requests (prompt, model, seeds, max_tokens, effort);
only client timeout 400 -> 1500 s and 32 -> 6 threads per shard, because 128 concurrent long reasoning calls timed out."""
import sys, concurrent.futures as cf
sys.path.insert(0, "outputs/topic-search/fresh-fields-and-personality/article-study")
import adaption
_A = adaption.Adaption
adaption.Adaption = lambda **k: _A(**{**k, "timeout": 1500})
_T = cf.ThreadPoolExecutor
import reserve3
reserve3.ThreadPoolExecutor = lambda n: _T(6)
reserve3.collect(int(sys.argv[1]), int(sys.argv[2]))
