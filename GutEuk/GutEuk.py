#!/usr/bin/env python3

# Author: Ming Yan, The Ohio State University
import os
import re
import gzip
import time
import utils
import glob
import argparse
import logging
import pandas as pd
from Bio import SeqIO
from Bio.SeqIO.FastaIO import SimpleFastaParser
from datetime import datetime

description = '''\
GutEuk -- A deep-learning-based two-stage classifier to distinguish contigs/MAGs of prokaryotes, fungi or protozoa origins.

Designed specifically for gut microbiome.

In the first stage, the inputs are classified as either prokaryotes or eukaryotes origin (fungi or protozoa).

In the second stage, the eukaryotic sequences are further classified as either fungi or protozoa.

'''

Usage = '''Usage: GutEuk -i <input_file> -o <output_dir> [options]/ GutEuk -h.
To run GutEuk on a test dataset: GutEuk -i test/test.fa -o ./'''

parser = argparse.ArgumentParser(description = description, usage = Usage)

parser.add_argument(
    "-i",
    "--input",
    metavar="input",
    help='''The path to the contigs file (FASTA or gzipped FASTA).
    If -b/--bin is provided, the input should be the dir containing individual bins (MAGs).''',
    type=str,
    required=True
)


parser.add_argument(
    "-b",
    "--bin",
    help="If provided, treat individual FASTA files as bins instead of contigs",
    required=False,
    action='store_true'
)

parser.add_argument(
    "-s1",
    "--stage1_confidence",
    metavar="stage1 confidence level",
    help='''Confidence level for stage1 classification:
    e.g. -s1 0.6: only give predictions when 60 percents of the input contig/bin fragments are classified as the same category.
    Default: 0.5.
    ''',
    required=False,
    type=float,
    default=0.5
)


parser.add_argument(
    "-s2",
    "--stage2_confidence",
    metavar="stage2 confidence level",
    help='''Confidence level for stage2 classification:
    e.g. -s2 0.6: only give predictions when 60 percents of the input contig/bin fragments are classified as the same category.
    Default: 0.5.
    ''',
    required=False,
    type=float,
    default=0.5
)


parser.add_argument(
    "-o",
    "--output_dir",
    metavar="output",
    help='''A path to output files.
    If -b/--bin is provided, the output is a csv file containing prediction results for the input bins (MAGs)''',
    default=None,
    required=True
)

parser.add_argument(
    "-m",
    "--min_len",
    help=f"""Minimum length of a sequence. Sequences shorter than min_len are discarded.
    Default: 5000 bp.""",
    type=int,
    default=5000
)


parser.add_argument(
    "-t", "--threads", help="Number of threads used. Default: 1.", type=int, default=1
)


parser.add_argument(
    "--to_fasta", help="Write predicted results to fasta files (for contigs only)", action='store_true'
)

args = parser.parse_args()


def open_fasta(path):
    """Plain or gzipped (.gz) FASTA, opened as text."""
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path)


def fasta_records(path):
    """(id, sequence) for each record, with the same id Bio.SeqIO assigns
    (first word of the header line)."""
    with open_fasta(path) as handle:
        for title, seq in SimpleFastaParser(handle):
            try:
                seqid = title.split(None, 1)[0]
            except IndexError:
                seqid = ""
            yield seqid, seq


def main():

    # config variables

    ## setting
    input_fasta = os.path.normpath(args.input)
    fasta_filename = os.path.basename(args.input)
    output_dir = os.path.normpath(args.output_dir)
    min_length = args.min_len
    to_fasta = args.to_fasta
    input_bin = args.bin

    if not input_bin:
        fasta_name_match = re.search(r"(.*).(fa|fasta|fna)(.gz)?$", fasta_filename)
        if fasta_name_match is None:
            parser.error(f"{fasta_filename}: the contigs file must end in .fa, .fasta or .fna (optionally followed by .gz)")
        fasta_filename_trailing_removed = fasta_name_match.group(1)


    threads = args.threads
    s1 = args.stage1_confidence
    s2 = args.stage2_confidence


    ## mise
    start_time = str(datetime.now()).split('.')[0]
    time_spent_start = time.time()

    if os.path.exists(output_dir):
        pass
    else:
        os.mkdir(output_dir)

    # create a log file, overwrite if existed
    if input_bin:
        logfile = f"{fasta_filename}_GutEuk_log.txt"
    else:
        logfile = f"{output_dir}/{fasta_filename_trailing_removed}_GutEuk_log.txt"
    if os.path.exists(logfile):
        os.remove(logfile)
    logging.basicConfig(filename=os.path.join(logfile), level=logging.INFO, format='%(message)s')
    logging.info(f"{parser.description}")

    # Each input sequence is cut into 5000 bp fragments (utils.fragment_record),
    # every fragment is classified in stage 1 and, if eukaryotic, in stage 2
    # (utils.classify_stream). Fragments are streamed through the worker
    # processes in chunks; no temporary files are written.
    # The calls below combine the fragment labels of each sequence/bin by the
    # majority rule.

    def contig_decisions(stage1_frags, stage2_frags):
        """stage*_frags: {origin: [fragment labels]}, in input order."""
        stage1_final_prediction = {}
        stage1_confidence_dic = {}
        for f, prediction in stage1_frags.items():
            # if the input sequence unfragmented (seq length < 10,000 bp)
            if len(prediction) == 1:
                stage1_final_prediction[f] = prediction[0]
                stage1_confidence_dic[f] = 1
            # if the input sequence fragmented, the final prediction for the original sequence determined based on the majority rule
            else:
                prediction_pro = prediction.count("prokaryotes")
                prediction_euk = prediction.count("eukaryotes")
                stage1_confidence = max(prediction_euk,prediction_pro) / (prediction_pro + prediction_euk)
                stage1_confidence_dic[f] = stage1_confidence
                if stage1_confidence > s1:
                    if prediction_pro > prediction_euk:
                        stage1_final_prediction[f] = "prokaryotes"
                    else:
                        stage1_final_prediction[f] = "eukaryotes"
                else:
                    stage1_final_prediction[f] = "undetermined"

        stage2_final_prediction = {}
        stage2_confidence_dic = {}
        for f, prediction in stage2_frags.items():
            if len(prediction) == 1:
                stage2_final_prediction[f] = prediction[0]
                stage2_confidence_dic[f] = 1
            else:
                prediction_fungi = prediction.count("fungi")
                prediction_protozoa = prediction.count("protozoa")
                stage2_confidence = max(prediction_protozoa,prediction_fungi) / (prediction_protozoa + prediction_fungi)
                stage2_confidence_dic[f] = stage2_confidence
                if stage2_confidence > s2:
                    if prediction_fungi > prediction_protozoa:
                        stage2_final_prediction[f] = "fungi"
                    else:
                        stage2_final_prediction[f] = "protozoa"
                else:
                    stage2_final_prediction[f] = "undetermined"
        stage1_final_prediction_df = pd.DataFrame.from_dict(stage1_final_prediction, orient = "index").rename(columns = {0:"stage1_prediction"})
        stage1_confidence_df = pd.DataFrame.from_dict(stage1_confidence_dic, orient = "index").rename(columns = {0:"stage1_confidence"})

        ## extreme case where all of the sequence fragments are of prokaryotic origins
        if len(stage2_final_prediction) == 0:
            final_output = pd.merge(stage1_final_prediction_df, stage1_confidence_df, left_index = True, right_index = True, how="left")
            final_output.loc[:,"stage2_prediction"] = "prokaryotes"
            final_output.loc[:,"stage2_confidence"] = 0
            final_output = final_output[["stage1_prediction", "stage2_prediction", "stage1_confidence", "stage2_confidence"]]
            final_output.reset_index(names = "sequence_id", inplace = True)
        ## other cases
        else:
            stage2_final_prediction_df = pd.DataFrame.from_dict(stage2_final_prediction, orient = "index").rename(columns = {0:"stage2_prediction"})
            stage2_confidence_df = pd.DataFrame.from_dict(stage2_confidence_dic, orient = "index").rename(columns = {0:"stage2_confidence"})
            final_output_tmp1 = pd.merge(stage1_final_prediction_df, stage2_final_prediction_df, left_index = True, right_index = True, how="left")
            final_output_tmp2 = pd.merge(final_output_tmp1, stage1_confidence_df, left_index = True, right_index = True, how="left")
            final_output = pd.merge(final_output_tmp2, stage2_confidence_df, left_index = True, right_index = True, how="left")
            final_output.reset_index(names = "sequence_id", inplace = True)
            final_output.stage2_prediction = final_output.stage2_prediction.fillna("prokaryotes")
            final_output.loc[list(final_output.query("stage1_prediction == 'prokaryotes'").index), "stage2_prediction"] = "prokaryotes"
            final_output.loc[list(final_output.query("stage1_prediction == 'prokaryotes'").index), "stage2_confidence"] = 0
            final_output.loc[list(final_output.query("stage1_prediction == 'undetermined'").index), "stage2_prediction"] = "undetermined"
            final_output.loc[list(final_output.query("stage1_prediction == 'undetermined'").index), "stage2_confidence"] = 0
        return final_output

    def bin_decisions(bin_list, bin_stage1, bin_stage2):
        """bin_stage1 / bin_stage2: {bin: [stage-1 / stage-2 fragment labels]};
        a bin with no sequence >= min_len has no entry."""
        stage1_predict = []
        stage2_predict = []
        stage1_confidence = []
        stage2_confidence = []
        for Bin in bin_list:
            stage1_labels = bin_stage1.get(Bin, [])
            stage2_labels = bin_stage2.get(Bin, [])

            if len(stage1_labels) == 0:
                logging.info(f"{Bin} does not have any contig that is longer than the minimal contig length")
                stage1_predict.append("NA")
                stage1_confidence.append("NA")
            else:
                eukaryotes_percent = stage1_labels.count("eukaryotes")/len(stage1_labels)
                prokaryotes_percent = 1 - eukaryotes_percent
                if eukaryotes_percent > prokaryotes_percent:
                    if eukaryotes_percent > s1:
                        stage1_predict.append("eukaryotes")
                        stage1_confidence.append(eukaryotes_percent)
                    else:
                        stage1_predict.append("undetermined")
                        stage1_confidence.append("NA")

                elif eukaryotes_percent == prokaryotes_percent:
                    stage1_predict.append("undetermined")
                    stage1_confidence.append("NA")

                else:
                    if prokaryotes_percent > s1:
                        stage1_predict.append("prokaryotes")
                        stage1_confidence.append(prokaryotes_percent)
                    else:
                        stage1_predict.append("undetermined")
                        stage1_confidence.append("NA")


            if stage1_predict[-1] != "eukaryotes":
                stage2_predict.append("NA")
                stage2_confidence.append("NA")

            else:
                if len(stage2_labels) == 0:
                    stage2_predict.append("NA")
                    stage2_confidence.append("NA")

                else:
                    # share among the bin's eukaryotic fragments (the ones classified in stage 2)
                    fungi_percent = stage2_labels.count("fungi")/len(stage2_labels)
                    protozoa_percent = 1 - fungi_percent

                    if fungi_percent > protozoa_percent:
                        if fungi_percent > s2:
                            stage2_predict.append("fungi")
                            stage2_confidence.append(fungi_percent)
                        else:
                            stage2_predict.append("undetermined")
                            stage2_confidence.append("NA")

                    elif fungi_percent == protozoa_percent:
                        stage2_predict.append("undetermined")
                        stage2_confidence.append("NA")

                    else:
                        if protozoa_percent > s2:
                            stage2_predict.append("protozoa")
                            stage2_confidence.append(protozoa_percent)
                        else:
                            stage2_predict.append("undetermined")
                            stage2_confidence.append("NA")

        bin_predict_out = pd.DataFrame.from_dict({"bin":bin_list, "stage1_prediction":stage1_predict, "stage1_confidence":stage1_confidence, "stage2_prediction":stage2_predict, "stage2_confidence":stage2_confidence })
        return bin_predict_out


    def write_to_fasta(final_output):
        prokaryotes = set(final_output.query('stage1_prediction == "prokaryotes"').sequence_id)
        eukaryotes = set(final_output.query('stage1_prediction == "eukaryotes"').sequence_id)
        protozoa = set(final_output.query('stage2_prediction == "protozoa"').sequence_id)
        fungi = set(final_output.query('stage2_prediction == "fungi"').sequence_id)

        with open(f"{output_dir}/{fasta_filename_trailing_removed}_GutEuk_prokaryotes.fasta", "w") as prokaryotes_out:
            with open(f"{output_dir}/{fasta_filename_trailing_removed}_GutEuk_eukaryotes.fasta", "w") as eukaryotes_out:
                with open(f"{output_dir}/{fasta_filename_trailing_removed}_GutEuk_protozoa.fasta", "w") as protozoa_out:
                    with open(f"{output_dir}/{fasta_filename_trailing_removed}_GutEuk_fungi.fasta", "w") as fungi_out:
                        with open_fasta(input_fasta) as handle:
                            for record in SeqIO.parse(handle, "fasta"):
                                if record.id in prokaryotes:
                                    SeqIO.write(record, prokaryotes_out, "fasta")
                                elif record.id in eukaryotes:
                                    SeqIO.write(record, eukaryotes_out, "fasta")
                                    if record.id in protozoa:
                                         SeqIO.write(record, protozoa_out, "fasta")
                                    elif record.id in fungi:
                                         SeqIO.write(record, fungi_out, "fasta")



    prediction_start = time.time()
    if input_bin:
        Bins = sorted(glob.glob(f"{input_fasta}/*.fa") + glob.glob(f"{input_fasta}/*.fasta") + glob.glob(f"{input_fasta}/*.fna"))
        bin_names = [re.search(r"(.*).(fa|fasta|fna)$", Bin.split("/")[-1]).group(1) for Bin in Bins]

        def bin_fragments():
            for bin_fasta, bin_name in zip(Bins, bin_names):
                for seqid, seq in fasta_records(bin_fasta):
                    for fid, origin, frag in utils.fragment_record(seqid, seq, min_length):
                        yield fid, (bin_name, origin), frag

        bin_stage1, bin_stage2 = {}, {}
        for _, (bin_name, _), p1, p2 in utils.classify_stream(bin_fragments(), threads):
            bin_stage1.setdefault(bin_name, []).append(p1)
            if p2 is not None:
                bin_stage2.setdefault(bin_name, []).append(p2)

        bin_level_predict_out = bin_decisions(bin_names, bin_stage1, bin_stage2)
        bin_level_predict_out.to_csv(f"{output_dir}/{fasta_filename}_GutEuk_output.csv", index = None)

    else:
        seqlength = {}
        def contig_fragments():
            for seqid, seq in fasta_records(input_fasta):
                seqlength[seqid] = len(seq)
                yield from utils.fragment_record(seqid, seq, min_length)

        stage1_frags, stage2_frags = {}, {}
        for _, origin, p1, p2 in utils.classify_stream(contig_fragments(), threads):
            stage1_frags.setdefault(origin, []).append(p1)
            if p2 is not None:
                stage2_frags.setdefault(origin, []).append(p2)

        seqlength_df = pd.DataFrame.from_dict(seqlength, orient = "index").reset_index(names = "sequence_id").rename(columns = {0:"contig_length"})
        final_output_tmp = contig_decisions(stage1_frags, stage2_frags)
        final_output_tmp['sequence_id'] = final_output_tmp['sequence_id'].astype(str)
        seqlength_df['sequence_id'] = seqlength_df['sequence_id'].astype(str)
        final_output = pd.merge(final_output_tmp, seqlength_df, on = "sequence_id")
        final_output.to_csv(f"{output_dir}/{fasta_filename_trailing_removed}_GutEuk_output.csv", index = None)
        if to_fasta:
            write_to_fasta(final_output)

    prediction_end = time.time()
    logging.info(f"Prediction finished in {prediction_end - prediction_start:.2f} secs")

    end_time = str(datetime.now()).split('.')[0]
    time_spent_end = time.time()

    logging.info(f"Start: {start_time}")
    logging.info(f"End: {end_time}")
    logging.info(f"Time spent: {time_spent_end - time_spent_start:.2f}")


if __name__ == "__main__":
    main()
