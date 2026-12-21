"""Load haplotypes and sample labels, split people into sets, and choose the SNP panel."""
import json
import shutil
import subprocess

import numpy as np
import pandas as pd

# HBB on chr11, GRCh38: the canonical transcript in Ensembl (ENST00000335295)
HBB = (5_225_464, 5_227_071)


def load_haplotypes(prefix):
    """Read the files from `bcftools convert --haplegendsample`.

    Returns positions (length S), sample IDs (length N), and haps, an int8
    array of shape (2N, S) where rows 2i and 2i + 1 are person i's haplotypes.
    """
    legend = pd.read_csv(f"{prefix}.legend.gz", sep=" ")        # id position a0 a1
    samples = pd.read_csv(f"{prefix}.samples", sep=" ")         # sample population group sex
    hap = pd.read_csv(f"{prefix}.hap.gz", sep=" ", header=None, dtype=np.int8)
    haps = hap.to_numpy().T              # file is SNPs x haplotypes; we want haplotypes x SNPs
    positions = legend["position"].to_numpy()
    sample_ids = samples["sample"].to_numpy()
    assert haps.shape == (2 * len(sample_ids), len(positions))
    assert np.all(np.diff(positions) >= 0), "legend should be sorted by position"
    return positions, sample_ids, haps


def connected_components(n, pairs):
    """Label each of n people with a family number: people joined by any
    chain of relative pairs share one (igraph's components() in R)."""
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        parent[root(a)] = root(b)
    return pd.factorize(np.array([root(i) for i in range(n)]))[0]


def load_metadata(path, sample_ids):
    """One row per person, in the order of sample_ids: id, population,
    region, family (people in one family are related, directly or through
    others), and related (whether the person has any relative in the set)."""
    raw = pd.read_csv(path, sep="\t", compression="gzip", dtype=str).set_index("s")
    missing = pd.Index(sample_ids).difference(raw.index)
    if len(missing):
        raise ValueError(f"{len(missing)} people have no metadata")
    raw = raw.loc[sample_ids]            # same people and order as the haplotypes
    labels = raw["hgdp_tgp_meta"].map(json.loads)
    kinship = raw["relatedness_inference"].map(json.loads)
    # Every pair listed in anyone's related_samples, if both are in this set.
    # (The "related" flag marks only the one of each pair gnomAD dropped, so
    # the lists, not the flag, give the pairs.)
    where = {s: i for i, s in enumerate(sample_ids)}
    pairs = [(where[a], where[r["s"]])
             for a, d in zip(sample_ids, kinship)
             for r in d["related_samples"] if r["s"] in where]
    meta = pd.DataFrame({
        "id": sample_ids,
        "population": labels.map(lambda d: d["population"]).to_numpy(),
        "region": labels.map(lambda d: d["genetic_region"]).to_numpy(),
        "family": connected_components(len(sample_ids), pairs),
    })
    meta["related"] = meta.groupby("family")["id"].transform("size") > 1
    return meta


def split_people(meta, rng, fractions=(0.6, 0.2, 0.2)):
    """Index arrays (positions in meta) for train, val, test, and heldout.

    Oceanian people, with any relatives, are held out for step 12. Families
    are never split: each family goes whole to one set, so no haplotype is
    shared between training and test. The rest divide about 60/20/20.
    """
    oceanian_families = meta.loc[meta["region"] == "OCE", "family"].unique()
    heldout = meta["family"].isin(oceanian_families).to_numpy()
    # shuffle the families, then fill train, val, and test in turn by head count
    sizes = meta.loc[~heldout].groupby("family").size()
    sizes = sizes.iloc[rng.permutation(len(sizes))]
    filled = sizes.cumsum() / sizes.sum()
    edges = np.cumsum(fractions)[:2]
    which = np.where(filled <= edges[0], "train", np.where(filled <= edges[1], "val", "test"))
    set_of_family = pd.Series(which, index=sizes.index)
    sets = np.where(heldout, "heldout", meta["family"].map(set_of_family).to_numpy())
    return {name: np.flatnonzero(sets == name) for name in ("train", "val", "test", "heldout")}


def choose_panel(haps, train_idx, positions, min_maf=0.1, min_spacing=3000):
    """Column indices of panel SNPs: minor allele frequency among training
    people at least min_maf, then thinned along the chromosome so that no two
    kept SNPs are closer than min_spacing bp (the first one is kept)."""
    rows = np.sort(np.concatenate([2 * train_idx, 2 * train_idx + 1]))   # both haplotypes of each person
    alt = haps[rows].mean(axis=0)        # alternate allele frequency, one per SNP
    maf = np.minimum(alt, 1 - alt)       # minor allele: the rarer of the two
    keep, last = [], -np.inf
    for j in np.flatnonzero(maf >= min_maf):
        if positions[j] - last >= min_spacing:
            keep.append(j)
            last = positions[j]
    return np.array(keep)


def nearest_snp(positions, panel, gene=HBB):
    """The panel SNP closest to the gene (distance 0 if inside it)."""
    p = positions[panel]
    distance = np.maximum.reduce([gene[0] - p, p - gene[1], np.zeros_like(p)])
    return panel[np.argmin(distance)], distance.min()


if __name__ == "__main__":
    prefix = "data/hbb"
    rng = np.random.default_rng(42)
    positions, sample_ids, haps = load_haplotypes(prefix)
    print(f"{len(sample_ids)} people, {haps.shape[0]} haplotypes, {len(positions)} SNPs")

    # allele frequencies over everyone should match bcftools' for the first SNPs
    if shutil.which("bcftools"):
        out = subprocess.run(
            f"bcftools +fill-tags {prefix}.bcf -- -t AF | bcftools query -f '%POS\\t%AF\\n' | head -10",
            shell=True, capture_output=True, text=True, check=True).stdout
        bcf = np.array([line.split("\t") for line in out.strip().split("\n")], dtype=float)
        assert np.array_equal(bcf[:, 0], positions[:10])
        gap = np.abs(bcf[:, 1] - haps[:, :10].mean(axis=0)).max()
        print(f"allele frequencies, first 10 SNPs: largest difference from bcftools {gap:.2g}")
    else:
        print("bcftools not on PATH: allele-frequency check skipped")

    meta = load_metadata(f"{prefix}.meta.tsv.bgz", sample_ids)
    print(f"{meta['related'].sum()} people have a relative in the set, "
          f"in {meta.loc[meta['related'], 'family'].nunique()} families")
    sets = split_people(meta, rng)
    print("set sizes:", {k: len(v) for k, v in sets.items()})

    every = np.concatenate(list(sets.values()))
    assert len(every) == len(meta) == len(np.unique(every)), "someone is in two sets, or in none"
    assert set(np.flatnonzero(meta["region"] == "OCE")) <= set(sets["heldout"])
    set_of = pd.Series("", index=meta.index)
    for name, idx in sets.items():
        set_of.iloc[idx] = name
    assert (meta.assign(s=set_of).groupby("family")["s"].nunique() == 1).all(), "a family is split"
    print("checks passed: no one in two sets, all Oceanians held out, no family split")

    panel = choose_panel(haps, sets["train"], positions)
    target, distance = nearest_snp(positions, panel)
    print(f"panel: {len(panel)} SNPs; target SNP at {positions[target]:,} bp, "
          f"{distance:,} bp from HBB")

    pd.DataFrame({"id": meta["id"], "set": set_of}).to_csv(f"{prefix}.split.tsv", sep="\t", index=False)
    pd.DataFrame({"column": panel, "position": positions[panel],
                  "target": panel == target}).to_csv(f"{prefix}.panel.tsv", sep="\t", index=False)
