"""Build a source-backed research dataset from the archived real price panel and 10-Ks."""
from pathlib import Path

import pandas as pd

from config import ROOT
from nlp_pipeline import acceptance_time, clean_filing


# Each reviewed clause identifies both the buyer's role and a specific supplier.
# Match the same disclosure separately in every accession, without carrying it
# backwards or filling gaps between filings. These are binary disclosures.
FOUNDRY = ("The majority of our front-end wafer manufacturing operations is outsourced "
           "to external foundries, including Taiwan Semiconductor Manufacturing Company Limited")
CLAUSES = {
    "AMD": [
        ("TSM", "We have foundry arrangements with Taiwan Semiconductor Manufacturing Company Limited"),
    ],
    "NVDA": [
        ("TSM", "We utilize foundries, such as Taiwan Semiconductor Manufacturing Company Limited"),
        ("MU", "We purchase memory from SK Hynix Inc., Micron Technology, Inc."),
    ],
    "AVGO": [
        ("TSM", FOUNDRY),
        ("UMC", FOUNDRY + ", or TSMC, primarily, as well as United Microelectronics Corporation"),
        ("AMKR", "We use third-party CMs for a significant majority of our assembly and test "
         "operations, including TSMC, Advanced Semiconductor Engineering, Inc., Foxconn "
         "Technology Group, Amkor Technology, Inc."),
    ],
}


def rebuild(data, archive, output):
    output.mkdir(parents=True, exist_ok=True)
    inventory, evidence, graphs = [], [], []
    for buyer, rules in CLAUSES.items():
        paths = sorted((archive / buyer).glob("10-K/*/full-submission.txt"))
        if not paths:
            raise ValueError(f"Missing filing archive for {buyer}")
        for path in paths:
            when = acceptance_time(path)
            if when is None:
                raise ValueError(f"Missing EDGAR acceptance timestamp for {path}")
            accession = path.parent.name
            text = clean_filing(path.read_text(encoding="utf-8", errors="replace"))
            links = set()
            for supplier, clause in rules:
                offset = text.find(clause)
                if offset >= 0:
                    links.add(supplier)
                    evidence.append((buyer, supplier, accession, when, clause, offset))
            inventory.append((when, buyer, accession, links))
    idx = data["returns_sup"].index
    for vintage in pd.date_range(idx[0].to_period("Q").start_time, idx[-1], freq="QS"):
        graph = pd.DataFrame(0., index=data["returns_sup"].columns, columns=data["returns_cust"].columns)
        for when, buyer, accession, links in sorted(inventory):
            if when >= vintage:
                break
            graph.loc[:, buyer] = 0.
            graph.loc[sorted(links), buyer] = 1.
        graphs.append((vintage, graph))
    pd.DataFrame(evidence, columns=["customer","supplier","accession","accepted_eastern",
                                    "source_clause","clean_text_offset"]).to_csv(output/"relationships.csv", index=False)
    pd.DataFrame([(t,b,a,len(s)) for t,b,a,s in inventory],
                 columns=["accepted_eastern","customer","accession","links"]).to_csv(output/"filings.csv", index=False)
    pd.DataFrame([(v,int(g.sum().sum())) for v,g in graphs],
                 columns=["vintage","active_links"]).to_csv(output/"vintages.csv", index=False)
    result = dict(data, graphs=graphs, meta=dict(data["meta"], relationship_method="reviewed issuer clauses v1"))
    (output/"data").mkdir(exist_ok=True)
    pd.to_pickle(result, output/"data/dataset.pkl")
    return result


if __name__ == "__main__":
    source = ROOT/"outputs/real/data"
    rebuild(pd.read_pickle(source/"dataset.pkl"), source/"sec-edgar-filings", ROOT/"outputs/real_reviewed")
