import json
from collections import Counter, defaultdict
import os

def get_stats(ids_list):
    counts = Counter()
    for ids in ids_list:
        for pair in zip(ids[:-1], ids[1:]):
            counts[pair] += 1
    return counts

def merge_ids(ids, pair, new_id):
    new_ids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i+1]) == pair:
            new_ids.append(new_id)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids

def train_bpe(corpus_path, target_vocab_size=1024, save_path="bpe_vocab.json"):
    print(f"Reading corpus from {corpus_path}...")
    with open(corpus_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Convert text into chunks of byte sequences to speed up counting
    # Splitting into smaller chunks keeps stats calculation fast
    chunks = text.split("\n\n")
    ids_list = [list(chunk.encode("utf-8")) for chunk in chunks if chunk]

    num_merges = target_vocab_size - 256
    merges = {} # (p0, p1) -> new_id

    print(f"Training BPE merges from 256 to {target_vocab_size}...")
    for i in range(num_merges):
        stats = get_stats(ids_list)
        if not stats:
            break
        best_pair = max(stats, key=stats.get)
        new_id = 256 + i
        merges[f"{best_pair[0]},{best_pair[1]}"] = new_id
        ids_list = [merge_ids(ids, best_pair, new_id) for ids in ids_list]
        
        if (i + 1) % 100 == 0 or i == num_merges - 1:
            print(f"Merge {i + 1}/{num_merges}: {best_pair} -> {new_id} (count: {stats[best_pair]})")

    bpe_data = {
        "vocab_size": 256 + len(merges),
        "merges": merges # stores pair string "id1,id2": new_id
    }

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(bpe_data, f, indent=2)

    print(f"BPE training complete! Saved to {save_path} with vocab size {bpe_data['vocab_size']}")

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    corpus = os.path.join(script_dir, "../data/train_corpus.txt")
    out_json = os.path.join(script_dir, "bpe_vocab.json")
    train_bpe(corpus, target_vocab_size=1024, save_path=out_json)