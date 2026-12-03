# WisecondorX

import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import Enum
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pysam
import typer

logger = logging.getLogger(__name__)


def load_convert_output(infile: Path) -> tuple[dict[str, np.ndarray], int]:
    """
    Load a conversion output file produced by wcx_convert.

    Supports the legacy .npz contract and the single-file parquet format.
    """

    if infile.suffix == ".npz":
        npzdata = np.load(infile, encoding="latin1", allow_pickle=True)
        try:
            sample = npzdata["sample"].item()
            binsize = int(npzdata["binsize"])
        finally:
            npzdata.close()
        return sample, binsize

    if infile.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]
        except (ImportError, ModuleNotFoundError) as error:
            raise ValueError(
                "Parquet input requires pyarrow to be installed"
            ) from error

        table = pq.read_table(infile)
        metadata = table.schema.metadata or {}

        try:
            binsize = int(metadata[b"wisecondorx.binsize"].decode("utf-8"))
        except KeyError as error:
            raise ValueError(
                "Parquet input is missing required metadata key: binsize"
            ) from error

        df = table.to_pandas()
        sample: dict[str, np.ndarray] = {}
        for chr_num in sorted(df["chr"].drop_duplicates().astype(int)):
            chr_df = df[df["chr"] == chr_num].sort_values("bin")
            sample[str(int(chr_num))] = chr_df["count"].to_numpy()

        return sample, binsize

    raise ValueError(f"Unsupported conversion output format: {infile.suffix}")


def _read_fetal_weights(
    infile: Path,
    binsize: int,
    chromosome_lengths: dict[str, int],
    bam_sample_id: str,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    required = {"chrom", "start", "is_valid_em", "p_fetal_em", "sample_id"}
    columns = set(pd.read_csv(infile, nrows=0).columns)
    missing = required - columns
    if missing:
        raise typer.BadParameter(
            f"Read table is missing required columns: {', '.join(sorted(missing))}"
        )

    valid_map = {"true": True, "false": False, "1": True, "0": False}
    counts = {
        chrom: np.zeros(int(length / float(binsize) + 1), dtype=np.float64)
        for chrom, length in chromosome_lengths.items()
    }
    valid_records = {chrom: 0 for chrom in chromosome_lengths}
    table_columns = required
    sample_ids: set[object] = set()
    standard_chroms = {str(chrom) for chrom in range(1, 25)}

    for df in pd.read_csv(
        infile,
        usecols=table_columns,
        dtype={"sample_id": "string"},
        chunksize=500_000,
    ):
        if "sample_id" in df:
            if df["sample_id"].isna().any():
                raise typer.BadParameter("sample_id must be set for every row")
            sample_ids.update(df["sample_id"].astype(str).unique())
            if len(sample_ids) > 1:
                raise typer.BadParameter("Read table must contain only one sample_id")

        valid = df["is_valid_em"].map(
            lambda value: valid_map.get(str(value).strip().lower())
        )
        if valid.isna().any():
            raise typer.BadParameter(
                "is_valid_em must contain only true/false or 1/0"
            )
        df = df.loc[valid]
        chrom_values = df["chrom"].astype("string").str.strip()
        if chrom_values.isna().any() or chrom_values.eq("").any():
            raise typer.BadParameter("chrom must be set for every valid row")
        try:
            starts = pd.to_numeric(df["start"], errors="raise").to_numpy(float)
            weights = pd.to_numeric(df["p_fetal_em"], errors="raise").to_numpy(
                float
            )
        except (TypeError, ValueError) as error:
            raise typer.BadParameter(
                "start and p_fetal_em must be numeric"
            ) from error

        if (
            not np.isfinite(starts).all()
            or (starts < 0).any()
            or not np.equal(starts, np.floor(starts)).all()
        ):
            raise typer.BadParameter("start must contain non-negative integers")
        if (
            not np.isfinite(weights).all()
            or (weights < 0).any()
            or (weights > 1).any()
        ):
            raise typer.BadParameter(
                "p_fetal_em values must be finite and in [0, 1]"
            )

        chroms = (
            chrom_values.str.lower()
            .str.replace(r"^chr", "", regex=True)
            .replace({"x": "23", "y": "24"})
        )
        recognized = chroms.isin(standard_chroms)
        absent = set(chroms[recognized].unique()) - counts.keys()
        if absent:
            raise typer.BadParameter(
                f"Read table chromosomes absent from BAM header: {', '.join(sorted(absent))}"
            )

        for chrom, chrom_counts in counts.items():
            chrom_mask = chroms.eq(chrom).to_numpy()
            chrom_starts = starts[chrom_mask]
            if (chrom_starts >= chromosome_lengths[chrom]).any():
                raise typer.BadParameter(
                    f"Read table start is outside chromosome {chrom}"
                )
            bin_indices = (chrom_starts.astype(np.int64) // binsize)
            counts[chrom] += np.bincount(
                bin_indices,
                weights=weights[chrom_mask],
                minlength=len(chrom_counts),
            )
            valid_records[chrom] += len(chrom_starts)

    if sample_ids != {bam_sample_id}:
        raise typer.BadParameter(
            f"Read table sample_id must match BAM read-group sample {bam_sample_id!r}"
        )
    if not any(float(chrom_counts.sum()) > 0 for chrom_counts in counts.values()):
        raise typer.BadParameter(
            "Read table has no valid reads with positive fetal weight"
        )

    return counts, valid_records


def _bam_sample_id(reads_file: pysam.AlignmentFile) -> str:
    read_groups = reads_file.header.to_dict().get("RG", [])
    if not read_groups or any(not read_group.get("SM") for read_group in read_groups):
        raise typer.BadParameter(
            "Weighted conversion requires an SM sample ID in every BAM read group"
        )
    sample_ids = {str(read_group["SM"]) for read_group in read_groups}
    if len(sample_ids) != 1:
        raise typer.BadParameter(
            "Weighted conversion requires exactly one BAM read-group sample ID (SM)"
        )
    return next(iter(sample_ids))


class ConvertOutput(Enum):
    BOTH = "both"
    NPZ = "npz"
    PARQUET = "parquet"


def wcx_convert(
    infile: Annotated[
        Path,
        typer.Argument(
            ...,
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            resolve_path=True,
            help="aligned reads input for conversion (.bam or .cram)",
        ),
    ],
    prefix: Annotated[Path, typer.Argument(..., help="Output prefix")],
    reference: Annotated[
        Path | None,
        typer.Option(
            "-r",
            "--reference",
            help="Fasta reference to be used during cram conversion",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            resolve_path=True,
        ),
    ] = None,
    binsize: Annotated[
        int, typer.Option("--binsize", help="Bin size (bp)")
    ] = 5000,
    normdup: Annotated[
        bool, typer.Option("--normdup", help="Do not remove duplicates")
    ] = False,
    threads: Annotated[
        int,
        typer.Option(
            "--threads",
            "-t",
            min=1,
            help="Number of threads for per-chromosome parallel conversion",
        ),
    ] = os.cpu_count() or 1,
    out_format: Annotated[
        ConvertOutput,
        typer.Option(
            "--out-format",
            "-o",
            case_sensitive=False,
            show_default=True,
            help='Output format, options are "npz", "parquet", or "both"',
        ),
    ] = ConvertOutput.NPZ,
    read_table: Annotated[
        Path | None,
        typer.Option(
            "--read-table",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            resolve_path=True,
            help="CSV with per-read fetal probabilities (weighted by p_fetal_em)",
        ),
    ] = None,
) -> None:
    """
    Convert and filter aligned reads to .npz or parquet format.
    """

    reads_file: pysam.AlignmentFile
    # check if infile has an index
    if infile.suffix == ".bam":
        if (
            not infile.with_suffix(infile.suffix + ".bai").exists()
            and not infile.with_suffix(infile.suffix + ".csi").exists()
        ):
            logger.warning(
                f"Input file {infile} does not have an index (.bai, .csi). Indexing prior to analysis..."
            )
            pysam.index(str(infile))
        reads_file = pysam.AlignmentFile(str(infile), "rb")
    elif infile.suffix == ".cram":
        if not reference:
            raise typer.BadParameter(
                "Cram inputs need a reference fasta provided through the '--reference' flag."
            )
        if not infile.with_suffix(infile.suffix + ".crai").exists():
            logger.warning(
                f"Input file {infile} does not have an index (.crai). Indexing prior to analysis..."
            )
            pysam.index(str(infile))
        reads_file = pysam.AlignmentFile(
            str(infile), "rc", reference_filename=str(reference)
        )
    else:
        raise typer.BadParameter(
            f"Input file {infile} should have extension .bam or .cram"
        )

    logger.info("Importing data ...")

    reads_seen = 0
    reads_kept = 0
    reads_mapq = 0
    reads_rmdup = 0
    reads_pairf = 0

    logger.info("Converting aligned reads")

    mode = "rb" if infile.suffix == ".bam" else "rc"
    ref_filename: str | None = str(reference) if reference else None
    weighted_counts: dict[str, np.ndarray] | None = None
    weighted_records: dict[str, int] = {}

    def process_chromosome(
        chromosome: str, chromosome_length: int, output_key: str
    ) -> tuple[str, np.ndarray, int, int, int, int, int]:
        local_reads_seen = 0
        local_reads_mapq = 0
        local_reads_rmdup = 0
        local_reads_pairf = 0
        larp = -1
        larp2 = -1

        logger.info(
            f"Working at {chromosome}; processing {int(chromosome_length / float(binsize) + 1)} bins"
        )
        if weighted_counts is not None:
            record_count = weighted_records[output_key]
            return (
                output_key,
                weighted_counts[output_key],
                record_count,
                record_count,
                0,
                0,
                0,
            )

        counts = np.zeros(
            int(chromosome_length / float(binsize) + 1),
            dtype=np.int32,
        )

        alignment_kwargs = {}
        if ref_filename:
            alignment_kwargs["reference_filename"] = ref_filename

        with pysam.AlignmentFile(
            str(infile), mode, **alignment_kwargs
        ) as local_reads_file:
            bam_chr = local_reads_file.fetch(chromosome)
            for read in bam_chr:
                read_start = read.reference_start
                if read.is_paired:
                    if not read.is_proper_pair:
                        local_reads_pairf += 1
                        continue
                    if (
                        not normdup
                        and larp == read_start
                        and larp2 == read.next_reference_start
                    ):
                        local_reads_rmdup += 1
                    else:
                        if read.mapping_quality >= 1:
                            location = read_start / binsize
                            counts[int(location)] += 1
                        else:
                            local_reads_mapq += 1

                    larp2 = read.next_reference_start
                    local_reads_seen += 1
                    larp = read_start
                else:
                    if not normdup and larp == read_start:
                        local_reads_rmdup += 1
                    else:
                        if read.mapping_quality >= 1:
                            location = read_start / binsize
                            counts[int(location)] += 1
                        else:
                            local_reads_mapq += 1

                    local_reads_seen += 1
                    larp = read_start

        local_reads_kept = int(sum(counts))
        return (
            output_key,
            counts,
            local_reads_seen,
            local_reads_kept,
            local_reads_mapq,
            local_reads_rmdup,
            local_reads_pairf,
        )

    jobs: list[tuple[str, int, str]] = []
    reads_per_chromosome_bin: dict[str, np.ndarray | None] = {}
    chromosome_lengths: dict[str, int] = {}
    for index, chromosome in enumerate(reads_file.references):
        if re.match(
            r"^(?:chr)?(?:[1-9]|1[0-9]|2[0-2]|[XY])$",
            chromosome,
            re.IGNORECASE,
        ):
            chr_num = chromosome.lower().lstrip("chr")
            if chr_num == "x":
                chr_num = "23"
            elif chr_num == "y":
                chr_num = "24"
            reads_per_chromosome_bin[chr_num] = None
            chromosome_length = reads_file.lengths[index]
            chromosome_lengths[chr_num] = chromosome_length
            jobs.append((chromosome, chromosome_length, chr_num))

    if read_table is not None:
        try:
            bam_sample_id = _bam_sample_id(reads_file)
            weighted_counts, weighted_records = _read_fetal_weights(
                read_table, binsize, chromosome_lengths, bam_sample_id
            )
        except Exception:
            reads_file.close()
            raise

    workers = min(len(jobs), threads)
    if workers > 0:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(process_chromosome, chrom, chrom_len, out_key)
                for chrom, chrom_len, out_key in jobs
            ]

            for future in as_completed(futures):
                (
                    chr_num,
                    counts,
                    local_reads_seen,
                    local_reads_kept,
                    local_reads_mapq,
                    local_reads_rmdup,
                    local_reads_pairf,
                ) = future.result()

                reads_per_chromosome_bin[chr_num] = counts
                reads_seen += local_reads_seen
                reads_kept += local_reads_kept
                reads_mapq += local_reads_mapq
                reads_rmdup += local_reads_rmdup
                reads_pairf += local_reads_pairf

    qual_info: dict[str, int | float | str | None] = {
        "mapped": reads_file.mapped,
        "unmapped": reads_file.unmapped,
        "no_coordinate": reads_file.nocoordinate,
        "filter_rmdup": reads_rmdup,
        "filter_mapq": reads_mapq,
        "pre_retro": reads_seen,
        "post_retro": reads_kept,
        "pair_fail": reads_pairf,
    }
    if weighted_counts is not None:
        qual_info["filter_rmdup"] = None
        qual_info["filter_mapq"] = None
        qual_info["pair_fail"] = None
        qual_info["weighted_fetal_reads"] = float(
            sum(float(counts.sum()) for counts in weighted_counts.values())
        )
        qual_info["weighting"] = "p_fetal_em"
        qual_info["quality_note"] = (
            "BAM totals; pre/post counts are valid standard-chromosome "
            "table rows; BAM read filters were not applied"
        )

    if out_format in {ConvertOutput.NPZ, ConvertOutput.BOTH}:
        np.savez_compressed(
            Path(f"{prefix}.npz"),
            binsize=binsize,
            sample=np.array(reads_per_chromosome_bin, dtype=object),
            quality=np.array(qual_info, dtype=object),
        )

    if out_format in {ConvertOutput.PARQUET, ConvertOutput.BOTH}:
        counts_frames = []
        chr_meta = []
        for chr_num in sorted(reads_per_chromosome_bin.keys(), key=int):
            counts = reads_per_chromosome_bin[chr_num]
            if counts is None:
                continue
            chr_int = int(chr_num)
            counts_frames.append(
                pd.DataFrame(
                    {
                        "chr": np.full(len(counts), chr_int, dtype=np.int16),
                        "bin": np.arange(len(counts), dtype=np.int32),
                        "count": counts.astype(
                            np.float64 if weighted_counts is not None else np.int32,
                            copy=False,
                        ),
                    }
                )
            )
            chr_meta.append(
                {
                    "chr": chr_int,
                    "n_bins": len(counts),
                    "binsize": int(binsize),
                }
            )

        counts_df = (
            pd.concat(counts_frames, ignore_index=True)
            if counts_frames
            else pd.DataFrame(columns=["chr", "bin", "count"])
        )

        table = pa.Table.from_pandas(counts_df, preserve_index=False)
        metadata = dict(table.schema.metadata or {})
        metadata.update(
            {
                b"wisecondorx.schema": b"convert-counts-v1",
                b"wisecondorx.binsize": str(int(binsize)).encode("utf-8"),
                b"wisecondorx.quality": json.dumps(
                    qual_info, separators=(",", ":")
                ).encode("utf-8"),
                b"wisecondorx.chromosomes": json.dumps(
                    chr_meta, separators=(",", ":")
                ).encode("utf-8"),
            }
        )
        if weighted_counts is not None:
            metadata[b"wisecondorx.weighting"] = b"p_fetal_em"
        table = table.replace_schema_metadata(metadata)
        pq.write_table(
            table,
            Path(f"{prefix}.parquet"),
            compression="zstd",
        )

    reads_file.close()
    logger.info("Finished conversion")
