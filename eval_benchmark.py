"""
Head-to-head Recall@K benchmark: pypdf baseline vs. custom pdfplumber pipeline.
Usage: python eval_benchmark.py --pdf data/novagrid_table_benchmark.pdf
"""

import argparse
import os
import sys
import chromadb
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from ingest import load_pdf, chunk_pages, EMBED_MODEL, CHUNK_SIZE, CHUNK_OVERLAP


# Ground-truth test cases: (query, list of substrings that MUST appear in retrieved context)
EVAL_SUITE_NOVAGRID = [
    # Category A: Dense Multi-Column Lookup (Table 1)
    ("What was APAC East's Q4 revenue and FY25 operating margin?", ["AP-E", "31.5", "25.3"]),
    ("Which operating region had the lowest FY25 operating margin, and what was its headcount?", ["EU-S", "17.9", "195"]),
    ("What was the consolidated global Q3 revenue across all regions?", ["TOTAL", "198.0"]),
    ("What were North America West's Q1 and Q2 revenues?", ["NA-W", "38.2", "40.1"]),
    ("How many staff work in EMEA North, and what was its FY25 total revenue?", ["EU-N", "290", "125.0"]),

    # Category B: Cross-Page Split-Table Queries (Table 2 & Table 3)
    ("What is the monthly cost, uptime, and primary owner of cluster CLU-124?", ["CLU-124", "12,750", "99.86", "Gallagher"]),
    ("Which clusters are owned by P. Deshmukh, and what are their monthly costs?", ["CLU-121", "31,400", "CLU-122", "18,900", "Deshmukh"]),
    ("Which cluster has the lowest monthly cost in the entire fleet, and what is its P99 latency?", ["CLU-127", "9,850", "82.0"]),
    ("What is the unit price, quantity ordered, and total spend for SKU HW-422?", ["HW-422", "19,400", "58,200"]),
    ("Which hardware SKU has a 10-year warranty, and who is its vendor?", ["HW-417", "IronFrame"]),
    ("List all hardware SKUs supplied by CryoFlow Ind and their lead times.", ["CryoFlow", "HW-408", "HW-420", "HW-424"]),

    # Category C: Wrapped-Text & Alignment Stress Queries (Table 4)
    ("What was the MTTR and severity of audit finding AUD-05?", ["AUD-05", "4.8", "Critical"]),
    ("Which audit finding remained Open at the end of FY2025, and what was its MTTR?", ["AUD-12", "Open", "52.0"]),
    ("What remediation was applied for AUD-06 (Data Residency), and in which quarter was it closed?", ["AUD-06", "Milan", "Q3"]),
    ("Which audit finding involved Sao Paulo SA-E1 failing an RTO target, and what was its MTTR?", ["AUD-11", "34.5"]),

    # Category D: Cross-Row Comparison & Policy-Plus-Table Reasoning
    ("Based on the Tier-1 SLA threshold of 45ms P99 latency, which Tier-1 cluster violates the policy?", ["CLU-120", "47.6", "99.94"]),
    ("Which hardware item in Table 3 had the highest total spend in FY2025?", ["HW-403", "126,000"]),
    ("Which hardware SKUs have a lead time strictly greater than 45 days (requiring one-quarter pre-ordering)?", ["HW-401", "HW-402", "HW-408", "HW-412", "HW-415", "HW-422"]),
    ("Which Critical severity audit findings were logged in FY2025, and which one was remediated faster?", ["AUD-01", "6.5", "AUD-05", "4.8"]),
    ("Between CLU-101 (Ashburn US-E1) and CLU-117 (Tokyo AP-NE1), which cluster has higher monthly cost and by how much?", ["CLU-101", "48,200", "CLU-117", "42,600"]),
]

EVAL_SUITE_SECI = [
    # Balance Sheet & Cross-Page Liabilities
    ("What were the Total Assets of SECI as at 31st March 2024 and 31st March 2023?", ["9,34,406.51", "7,84,484.40"]),
    ("What were the Total Current Liabilities of SECI as at 31st March 2024 and 31st March 2023?", ["4,72,403.43", "3,89,831.67"]),

    # Statement of Profit & Loss (Cross-Page)
    ("What were SECI's Revenue from Operations and Profit for the year ended 31st March 2024?", ["13,03,506.96", "51,092.12"]),
    ("What were the Basic and Diluted Earnings Per Equity Share for FY 2024 and FY 2023?", ["377.34", "279.74"]),

    # Cash Flow Statement
    ("What was SECI's net cash flow from Operating Activities (A) and Investing Activities (B) for FY 2024?", ["1,88,053.22", "2,41,055.63"]),

    # Notes to Accounts & Disclosures
    ("What was SECI's investment value in Rewa Ultra Mega Solar Limited as at 31st March 2024 and 2023?", ["Rewa Ultra Mega Solar", "5,290.16", "3,922.41"]),
    ("Under Note 30 (Other Financial Liabilities), what were the balances for Payment Security Funds and Unbilled payables as at 31st March 2024?", ["1,66,224.74", "1,19,722.03"]),
    ("What were the Limits Utilized as on 31.03.2024 for HDFC Bank and Kotak Mahindra Bank under Non Fund Based Limits?", ["HDFC Bank", "29,121.43", "Kotak Mahindra Bank", "9,544.88"]),
    ("Who were SECI's major customers contributing more than 10% of total revenues in 2023-24, and what were their revenue figures?", ["U.P. Power Corporation", "1,71,192.11", "Rajasthan Urja Vikas", "1,48,437.97"]),
    ("What was the CSR amount required to be spent, actual amount spent, and excess CSR spent for FY 2023-24?", ["628.86", "649.10", "20.24"]),
]

EVAL_SUITE_GDP = [
    # Table 1: Annual Growth Rates (5-Page Split Table)
    ("In 1957-58, what were the annual GDP growth rates for Agriculture, Forestry & Fishing (AFF) and Total GDP?", ["1957-58", "-4.49", "-1.2"]),
    ("In 1975-76, what were the annual GDP growth rates for AFF and Construction (Const)?", ["1975-76", "12.9", "14.3"]),
    ("In 1988-89, what were the annual growth rates for AFF, Mining & Quarrying (MQ), and Total GDP?", ["1988-89", "15.6", "16.2", "10.2"]),
    ("In 2007-08, what were the annual growth rates for Manufacturing (Man), Trade, Hotels & Restaurants (THR), and Total GDP?", ["2007-08", "14.2", "15.9", "10.3"]),

    # Table 2 & Table 3: Summary Growth Tables
    ("In Table 2, what were the average annual growth rates of EGW and TSC in the pre-reform vs. post-reform periods?", ["9.28", "6.28", "5.80", "10.6"]),
    ("In Table 3, what were the trend growth rates of Total GDP for the entire period, pre-reform period, and post-reform period?", ["4.5", "3.7", "6.6"]),

    # Table 4: Share of GDP (5-Page Split Table)
    ("In 1950-51, what were the GDP shares of AFF, Manufacturing (Man), and CSPS?", ["1950-51", "55.11", "8.90", "10.57"]),
    ("In 1990-91, what were the GDP shares of AFF, THR, and FIRB?", ["1990-91", "31.37", "12.1", "10.6"]),
    ("In 2000-01, what were the GDP shares of AFF, TSC, and CSPS?", ["2000-01", "23.89", "7.96", "14.98"]),
    ("In 2010-11, what were the GDP shares of AFF, THR, and FIRB?", ["2010-11", "15.23", "16.0", "15.9"]),
]

EVAL_SUITE_BUDGET = [
    # Direct Taxes: TCS Rationalisation Table (Cross-Page)
    ("What are the current and proposed TCS rates for the sale of tendu leaves and sale of scrap?", ["tendu leaves", "5%", "2%", "scrap", "1%"]),
    ("What is the proposed TCS rate for the sale of an overseas tour programme package?", ["overseas tour", "2%"]),

    # Indirect Taxes: Customs Duty Rate Reductions C.1 (Cross-Page)
    ("What are the Basic Customs Duty rate changes for Monazite and Sodium antimonate for solar glass?", ["Monazite", "2.5%", "Sodium antimonate", "7.5%", "Nil"]),
    ("What is the tariff item and Basic Customs Duty change for Control and Absorber Rods for nuclear power?", ["8401 40 00", "7.5%", "Nil"]),
    ("What is the Basic Customs Duty change for the 17 new drugs/medicines added to List 3?", ["17 new drugs", "5%/10%", "Nil"]),
    ("What is the Basic Customs Duty change for all dutiable goods imported for personal use under Chapter heading 9804?", ["9804", "10%/20%", "10%"]),

    # Indirect Taxes: Customs Duty Increases C.2
    ("What is the Basic Customs Duty increase for Potassium hydroxide?", ["Potassium hydroxide", "Nil", "7.5%"]),
    ("What is the revised Basic Customs Duty for umbrellas under tariff items 6601 9100 and 6601 9900?", ["6601 9100", "60 per piece"]),

    # Indirect Taxes: Lapsed Exemptions C.3.1 & Central Excise NCCD E.2
    ("In Table C.3.1 (exemptions lapsing from 02.02.2026), what are the S. No. entries in Table I of 45/2025-Customs for INVAR and Loco simulators?", ["INVAR", "213", "Loco simulators", "310"]),
    ("Under Central Excise (E.2), what is the NCCD rate revision for Chewing tobacco and Jarda scented tobacco?", ["Chewing tobacco", "Jarda scented tobacco", "25%", "60%"]),
]

BENCHMARKS = [
    ("data/novagrid_table_benchmark.pdf", EVAL_SUITE_NOVAGRID),
    ("data/Solar_Energy_Corporation_of_India_Limited_benchmark_sheet.pdf", EVAL_SUITE_SECI),
    ("data/The-Growth-of-Gross-Domestic-Product-GDP-by-Economic-Activity-of-Different-Sectors-in-India-1950-51-to-2010-11-1.pdf", EVAL_SUITE_GDP),
    ("data/budget_speech.pdf", EVAL_SUITE_BUDGET),
]


def build_pypdf_chunks(pdf_path: str) -> list[str]:
    reader = PdfReader(pdf_path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = []
    for page in reader.pages:
        text = page.extract_text() or ""
        chunks.extend(splitter.split_text(text))
    return chunks


def build_pdfplumber_chunks(pdf_path: str) -> list[str]:
    blocks = load_pdf(pdf_path)
    chunks = chunk_pages(blocks)
    return [c["text"] for c in chunks]


def evaluate_hits(name: str, texts: list[str], suite: list, model: SentenceTransformer, k: int = 3) -> int:
    client = chromadb.Client()
    col = client.create_collection(name=name, metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[f"{name}_{i}" for i in range(len(texts))],
        embeddings=model.encode(texts, show_progress_bar=False).tolist(),
        documents=texts,
    )

    hits = 0
    for query, expected_terms in suite:
        q_emb = model.encode(query).tolist()
        res = col.query(query_embeddings=[q_emb], n_results=k, include=["documents"])
        retrieved = "\n".join(res["documents"][0]).lower()
        if all(term.lower() in retrieved for term in expected_terms):
            hits += 1

    client.delete_collection(name=name)  # prevents name clash on next PDF
    return hits


if __name__ == "__main__":
    embedder = SentenceTransformer(EMBED_MODEL)
    total_queries = total_base_hits = total_custom_hits = 0

    for idx, (pdf_path, suite) in enumerate(BENCHMARKS):
        pypdf_texts = build_pypdf_chunks(pdf_path)
        plumber_texts = build_pdfplumber_chunks(pdf_path)

        base_hits = evaluate_hits(f"pypdf_{idx}", pypdf_texts, suite, embedder, k=3)
        custom_hits = evaluate_hits(f"plumber_{idx}", plumber_texts, suite, embedder, k=3)

        total_queries += len(suite)
        total_base_hits += base_hits
        total_custom_hits += custom_hits

        print(f"{os.path.basename(pdf_path)}: "
              f"pypdf {base_hits}/{len(suite)} ({base_hits/len(suite)*100:.1f}%) -> "
              f"pdfplumber {custom_hits}/{len(suite)} ({custom_hits/len(suite)*100:.1f}%)")

    print(f"\nOVERALL ({len(BENCHMARKS)} PDFs / {total_queries} queries): "
          f"pypdf {total_base_hits/total_queries*100:.1f}% -> "
          f"pdfplumber {total_custom_hits/total_queries*100:.1f}%")