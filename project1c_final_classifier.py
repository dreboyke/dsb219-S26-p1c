#!/usr/bin/env python3
"""
Project 1c Metagenomics Classifier

Input:
    project1c_genome_N.fasta files
    project1c_reads.fasta

Output:
    project1c_predictions.txt

Output format:
    >read_0<TAB>Genome_Number_7

This script also works on the provided sample folder:
    project1c_sample_genome_N.fasta
    project1c_sample_reads.fasta
    project1c_sample_answers.txt

Core strategy:
    1. Build a k-mer index for each genome.
    2. Score each read against all genomes using seed votes + local ungapped alignment.
    3. Estimate which genomes are truly present by counting best hits.
    4. Reassign every read only among likely-present genomes.

Why two passes?
    The assignment says reads may map to more than one genome because of repeated/shared regions.
    A genome with a few shared hits is not necessarily present.
"""

from collections import defaultdict, Counter
from pathlib import Path
import argparse
import re
import sys


# ----------------------------
# Main tunable settings
# ----------------------------
K = 15
MAX_KMER_FREQ = 200
TOP_CANDIDATES_PER_GENOME = 30

MATCH_SCORE = 2
MISMATCH_SCORE = -1

# For ~50 bp reads, perfect ungapped score is ~100.
MIN_FIRST_PASS_SCORE = 70

# Genome presence settings.
# First, keep genomes with at least this fraction of the best genome's confident-hit count.
PRESENT_FRACTION_OF_MAX = 0.10

# Keep at least the top N genomes even if thresholding is too strict.
MIN_PRESENT_GENOMES_TO_KEEP = 1

# For Project 1c sample, there are 2 true genomes.
# For the real assignment, the prompt says "a small number" are present.
# Leave this as None unless you know the exact number.
MAX_PRESENT_GENOMES_TO_KEEP = None


DNA_COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(seq: str) -> str:
    return seq.translate(DNA_COMPLEMENT)[::-1].upper()


def read_fasta_records(path: str):
    records = []
    header = None
    seq_parts = []

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(seq_parts).upper()))
                header = line[1:].strip()
                seq_parts = []
            else:
                seq_parts.append(line.upper())

    if header is not None:
        records.append((header, "".join(seq_parts).upper()))

    return records


def genome_label_from_path(path: Path) -> str:
    """
    project1c_genome_7.fasta        -> Genome_Number_7
    project1c_sample_genome_7.fasta -> Genome_Number_7
    """
    match = re.search(r"genome_(\d+)", path.stem)
    if not match:
        raise ValueError(f"Could not parse genome number from filename: {path.name}")
    return f"Genome_Number_{match.group(1)}"


def build_kmer_index(reference: str, k: int, max_kmer_freq: int):
    raw_index = defaultdict(list)

    for i in range(0, len(reference) - k + 1):
        kmer = reference[i:i + k]
        if "N" in kmer:
            continue
        raw_index[kmer].append(i)

    # Drop highly repetitive k-mers because they create noisy candidate starts.
    return {
        kmer: positions
        for kmer, positions in raw_index.items()
        if len(positions) <= max_kmer_freq
    }


def seed_offsets(read_len: int, k: int):
    if read_len < k:
        return []

    if read_len == k:
        return [0]

    return sorted(set([
        0,
        max(0, (read_len - k) // 4),
        max(0, (read_len - k) // 2),
        max(0, 3 * (read_len - k) // 4),
        read_len - k,
    ]))


def candidate_starts_for_oriented_read(oriented_read: str, index, k: int):
    votes = Counter()

    for offset in seed_offsets(len(oriented_read), k):
        kmer = oriented_read[offset:offset + k]
        if "N" in kmer:
            continue

        for ref_pos in index.get(kmer, []):
            candidate_start = ref_pos - offset
            if candidate_start >= 0:
                votes[candidate_start] += 1

    return votes


def candidate_starts(read: str, index, k: int):
    """
    Returns candidate starts for both forward and reverse-complement orientations.
    """
    votes = Counter()

    forward_votes = candidate_starts_for_oriented_read(read, index, k)
    reverse_votes = candidate_starts_for_oriented_read(revcomp(read), index, k)

    for start, count in forward_votes.items():
        votes[(start, "+")] += count

    for start, count in reverse_votes.items():
        votes[(start, "-")] += count

    return votes


def ungapped_alignment_score(read: str, reference: str, candidate_start: int, orientation: str):
    """
    Local-ish ungapped alignment around the candidate start.

    This is enough for Project 1c if reads are generated like Project 1a,
    where substitution errors dominate. It also avoids the runtime blowup of
    full dynamic programming across every genome/read combination.
    """
    query = read if orientation == "+" else revcomp(read)

    best_score = -10**9
    best_start = None

    # Try a small shift window around the seed-derived candidate.
    # This protects against seed offset noise.
    for start in range(max(0, candidate_start - 3), min(len(reference), candidate_start + 4)):
        ref_segment = reference[start:start + len(query)]
        if len(ref_segment) < len(query):
            continue

        matches = 0
        for a, b in zip(query, ref_segment):
            if a == b:
                matches += 1

        mismatches = len(query) - matches
        score = MATCH_SCORE * matches + MISMATCH_SCORE * mismatches

        if score > best_score:
            best_score = score
            best_start = start

    return best_score, best_start


def best_score_against_genome(read: str, genome: dict):
    """
    Returns:
        None if no seed hit exists.
        Otherwise:
            {
                "score": int,
                "votes": int,
                "label": genome label,
                "start": best start,
                "orientation": "+" or "-"
            }
    """
    candidates = candidate_starts(read, genome["index"], K)

    if not candidates:
        return None

    best = None

    for (candidate_start, orientation), votes in candidates.most_common(TOP_CANDIDATES_PER_GENOME):
        align_score, refined_start = ungapped_alignment_score(
            read=read,
            reference=genome["sequence"],
            candidate_start=candidate_start,
            orientation=orientation,
        )

        # Seed votes help break ties between similarly scoring local alignments.
        combined_score = align_score + 2 * votes

        result = {
            "score": combined_score,
            "alignment_score": align_score,
            "votes": votes,
            "label": genome["label"],
            "start": refined_start,
            "orientation": orientation,
        }

        if best is None:
            best = result
        elif (result["score"], result["votes"]) > (best["score"], best["votes"]):
            best = result

    return best


def load_genomes(genome_glob: str):
    genome_paths = sorted(Path(".").glob(genome_glob))

    if not genome_paths:
        raise FileNotFoundError(f"No genome files found matching: {genome_glob}")

    genomes = []

    for path in genome_paths:
        records = read_fasta_records(str(path))
        if len(records) != 1:
            raise ValueError(f"Expected one genome sequence in {path.name}, found {len(records)} records")

        _, sequence = records[0]
        label = genome_label_from_path(path)
        index = build_kmer_index(sequence, K, MAX_KMER_FREQ)

        genomes.append({
            "path": path,
            "label": label,
            "sequence": sequence,
            "index": index,
        })

        print(f"Loaded {path.name}: {label}, length={len(sequence)}, indexed_kmers={len(index)}")

    return genomes


def load_reads(reads_file: str):
    reads = read_fasta_records(reads_file)
    if not reads:
        raise ValueError(f"No reads found in {reads_file}")

    print(f"Loaded {len(reads)} reads from {reads_file}")
    lengths = [len(seq) for _, seq in reads]
    print(f"Read length range: {min(lengths)}-{max(lengths)}")

    return reads


def score_all_reads_against_all_genomes(reads, genomes):
    """
    Precomputes all useful scores once.

    Returns:
        dict: read_header -> list of result dicts sorted best to worst
    """
    all_scores = {}

    for i, (read_header, read_seq) in enumerate(reads, start=1):
        if i % 1000 == 0:
            print(f"Scored {i}/{len(reads)} reads")

        read_results = []

        for genome in genomes:
            result = best_score_against_genome(read_seq, genome)
            if result is not None:
                read_results.append(result)

        read_results.sort(
            key=lambda x: (x["score"], x["alignment_score"], x["votes"]),
            reverse=True
        )

        all_scores[read_header] = read_results

    return all_scores


def infer_present_genomes(all_scores):
    """
    Count first-pass best hits to infer which genomes are really present.
    """
    counts = Counter()

    for read_header, results in all_scores.items():
        if not results:
            continue

        best = results[0]

        if best["alignment_score"] >= MIN_FIRST_PASS_SCORE:
            counts[best["label"]] += 1

    if not counts:
        raise RuntimeError(
            "No confident first-pass genome hits. Try lowering MIN_FIRST_PASS_SCORE or K."
        )

    print("\nFirst-pass best-hit counts:")
    for label, count in counts.most_common():
        print(f"  {label}: {count}")

    max_count = max(counts.values())
    threshold = max(1, int(max_count * PRESENT_FRACTION_OF_MAX))

    present = [
        label
        for label, count in counts.most_common()
        if count >= threshold
    ]

    if len(present) < MIN_PRESENT_GENOMES_TO_KEEP:
        present = [label for label, _ in counts.most_common(MIN_PRESENT_GENOMES_TO_KEEP)]

    if MAX_PRESENT_GENOMES_TO_KEEP is not None:
        present = present[:MAX_PRESENT_GENOMES_TO_KEEP]

    print(f"\nPresence threshold: {threshold}")
    print("Likely-present genomes:")
    for label in present:
        print(f"  {label}")

    return set(present), counts


def assign_reads(reads, all_scores, present_labels, abundance_counts):
    assignments = []

    for read_header, read_seq in reads:
        results = all_scores.get(read_header, [])

        # Restrict assignment to likely-present genomes.
        filtered = [
            result
            for result in results
            if result["label"] in present_labels
        ]

        if filtered:
            # Tie-breaker: score first, then alignment score, then votes, then abundance.
            filtered.sort(
                key=lambda x: (
                    x["score"],
                    x["alignment_score"],
                    x["votes"],
                    abundance_counts[x["label"]],
                ),
                reverse=True
            )
            label = filtered[0]["label"]
        else:
            # Rare fallback. If no selected genome got a seed hit, use the most abundant present genome.
            label = max(present_labels, key=lambda x: abundance_counts[x])

        assignments.append((read_header, label))

    return assignments


def write_predictions(assignments, output_file: str):
    with open(output_file, "w") as f:
        for read_header, label in assignments:
            f.write(f">{read_header}\t{label}\n")

    print(f"\nWrote prediction file: {output_file}")


def check_against_answers(output_file: str, answers_file: str):
    predicted = {}
    with open(output_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(f"Bad prediction line: {line}")
            predicted[parts[0]] = parts[1]

    truth = {}
    with open(answers_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(f"Bad answer line: {line}")
            truth[parts[0]] = parts[1]

    total = len(truth)
    correct = 0

    for read_header, true_label in truth.items():
        if predicted.get(read_header) == true_label:
            correct += 1

    accuracy = correct / total if total else 0.0

    print(f"\nSample answer check:")
    print(f"  Correct: {correct}/{total}")
    print(f"  Accuracy: {accuracy:.4f}")

    return accuracy


def autodetect_default_files():
    """
    Prefer real Project 1c files if present.
    Otherwise fall back to sample files.
    """
    real_genomes = list(Path(".").glob("project1c_genome_*.fasta"))
    sample_genomes = list(Path(".").glob("project1c_sample_genome_*.fasta"))

    if real_genomes and Path("project1c_reads.fasta").exists():
        return "project1c_genome_*.fasta", "project1c_reads.fasta", "project1c_predictions.txt"

    if sample_genomes and Path("project1c_sample_reads.fasta").exists():
        return "project1c_sample_genome_*.fasta", "project1c_sample_reads.fasta", "project1c_sample_predictions.txt"

    return "project1c_genome_*.fasta", "project1c_reads.fasta", "project1c_predictions.txt"


def main():
    default_glob, default_reads, default_output = autodetect_default_files()

    parser = argparse.ArgumentParser()
    parser.add_argument("--genome-glob", default=default_glob)
    parser.add_argument("--reads", default=default_reads)
    parser.add_argument("--output", default=default_output)
    parser.add_argument("--answers", default=None)
    args = parser.parse_args()

    print(f"Genome glob: {args.genome_glob}")
    print(f"Reads file: {args.reads}")
    print(f"Output file: {args.output}")

    genomes = load_genomes(args.genome_glob)
    reads = load_reads(args.reads)

    all_scores = score_all_reads_against_all_genomes(reads, genomes)
    present_labels, abundance_counts = infer_present_genomes(all_scores)
    assignments = assign_reads(reads, all_scores, present_labels, abundance_counts)
    write_predictions(assignments, args.output)

    answers_file = args.answers
    if answers_file is None:
        candidate = Path(args.reads).with_name(args.reads.replace("reads.fasta", "answers.txt"))
        if candidate.exists():
            answers_file = str(candidate)

    if answers_file and Path(answers_file).exists():
        check_against_answers(args.output, answers_file)


if __name__ == "__main__":
    main()
