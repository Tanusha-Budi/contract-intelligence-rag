"""
build_golden_dataset.py
-----------------------
Generates eval/golden_dataset.json — a golden Q&A dataset for the
Contract Intelligence Assistant.

Each entry contains:
  - question            : the evaluation question
  - expected_answer     : ground-truth answer
  - source_document     : filename of the contract containing the answer
  - expected_source_chunks : list of clause references / section numbers
  - category            : which contract field is being tested
  - type                : "single_document" or "cross_document"

Run:
    python eval/build_golden_dataset.py
"""

import json
import os

OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "golden_dataset.json")

# ── Single-document Q&A pairs ──────────────────────────────────────────────

NDA_TECHCORP = "nda_techcorp_innovate.txt"
EMPLOYMENT = "employment_agreement_senior_engineer.txt"
MSA_CLOUDBASE = "master_service_agreement_cloudbase.txt"
CONTRACTOR_DATAVIZ = "independent_contractor_agreement_dataviz.txt"
SOFTWARE_LICENSE = "software_license_agreement_securestack.txt"
SLA_NEXUS = "service_level_agreement_nexus.txt"

single_document_cases = [

    # ── NDA: TechCorp / Innovate Solutions ────────────────────────────────

    {
        "id": "nda_001",
        "question": "Who are the parties to the TechCorp / Innovate Solutions NDA?",
        "expected_answer": (
            "The parties are TechCorp Inc., a Delaware corporation (Disclosing Party), "
            "and Innovate Solutions Ltd., a New York limited liability company (Receiving Party)."
        ),
        "source_document": NDA_TECHCORP,
        "expected_source_chunks": ["Preamble / opening paragraph"],
        "category": "parties",
        "type": "single_document",
    },
    {
        "id": "nda_002",
        "question": "What is the effective date of the TechCorp NDA?",
        "expected_answer": "January 15, 2024.",
        "source_document": NDA_TECHCORP,
        "expected_source_chunks": ["Preamble / opening paragraph"],
        "category": "effective_date",
        "type": "single_document",
    },
    {
        "id": "nda_003",
        "question": "How long do the confidentiality obligations last under the TechCorp NDA?",
        "expected_answer": (
            "The Agreement itself lasts three (3) years from the Effective Date. "
            "However, the confidentiality obligations survive termination and remain "
            "binding for five (5) years from the date of disclosure of each item of "
            "Confidential Information."
        ),
        "source_document": NDA_TECHCORP,
        "expected_source_chunks": ["Section 3 – Term and Duration of Confidentiality"],
        "category": "nda_duration",
        "type": "single_document",
    },
    {
        "id": "nda_004",
        "question": "What is the termination notice period in the TechCorp NDA?",
        "expected_answer": (
            "Either party may terminate upon thirty (30) days prior written notice. "
            "After termination, the Receiving Party must return or destroy all "
            "Confidential Information and certify such destruction within fifteen (15) days."
        ),
        "source_document": NDA_TECHCORP,
        "expected_source_chunks": ["Section 4 – Termination"],
        "category": "termination_notice",
        "type": "single_document",
    },
    {
        "id": "nda_005",
        "question": "Which jurisdiction governs the TechCorp NDA?",
        "expected_answer": (
            "The Agreement is governed by the laws of the State of Delaware. "
            "Disputes are subject to the exclusive jurisdiction of the state and "
            "federal courts in New Castle County, Delaware."
        ),
        "source_document": NDA_TECHCORP,
        "expected_source_chunks": ["Section 6 – Governing Law and Jurisdiction"],
        "category": "governing_law",
        "type": "single_document",
    },
    {
        "id": "nda_006",
        "question": "What is the stated purpose of the TechCorp / Innovate Solutions NDA?",
        "expected_answer": (
            "The parties wish to explore a potential business relationship involving "
            "joint product development in the field of artificial intelligence and "
            "machine learning."
        ),
        "source_document": NDA_TECHCORP,
        "expected_source_chunks": ["Recitals"],
        "category": "purpose",
        "type": "single_document",
    },

    # ── Employment Agreement: Senior Software Engineer ─────────────────────

    {
        "id": "emp_001",
        "question": "Who are the parties to the Senior Engineer employment agreement?",
        "expected_answer": (
            "The parties are Apex Technologies Corporation (Company) and Jordan Rivera (Employee)."
        ),
        "source_document": EMPLOYMENT,
        "expected_source_chunks": ["Preamble / opening paragraph"],
        "category": "parties",
        "type": "single_document",
    },
    {
        "id": "emp_002",
        "question": "What is the termination notice period in the Apex Technologies employment agreement?",
        "expected_answer": (
            "The Employee must give sixty (60) days prior written notice to resign. "
            "The Company may terminate without cause on thirty (30) days prior written "
            "notice (or pay in lieu). Termination for cause is immediate."
        ),
        "source_document": EMPLOYMENT,
        "expected_source_chunks": ["Section 8 – Termination"],
        "category": "termination_notice",
        "type": "single_document",
    },
    {
        "id": "emp_003",
        "question": "What are the non-compete terms in the Apex Technologies employment agreement?",
        "expected_answer": (
            "Employee may not directly or indirectly engage with any business that "
            "directly competes with the Company's primary products within a fifty (50) "
            "mile radius of any Company office where Employee worked, for twelve (12) "
            "months following termination."
        ),
        "source_document": EMPLOYMENT,
        "expected_source_chunks": ["Section 6 – Non-Compete"],
        "category": "non_compete",
        "type": "single_document",
    },
    {
        "id": "emp_004",
        "question": "How long do confidentiality obligations last for the employee after leaving Apex Technologies?",
        "expected_answer": (
            "Confidentiality obligations continue indefinitely for trade secrets, and "
            "for three (3) years post-termination for all other Confidential Information."
        ),
        "source_document": EMPLOYMENT,
        "expected_source_chunks": ["Section 5.2 – Duration"],
        "category": "nda_duration",
        "type": "single_document",
    },
    {
        "id": "emp_005",
        "question": "What severance does the employee receive if terminated without cause at Apex Technologies?",
        "expected_answer": (
            "Three (3) months of base salary, conditioned upon execution of a mutual release of claims."
        ),
        "source_document": EMPLOYMENT,
        "expected_source_chunks": ["Section 8.4 – Severance"],
        "category": "severance",
        "type": "single_document",
    },
    {
        "id": "emp_006",
        "question": "What is the governing law for the Apex Technologies employment agreement?",
        "expected_answer": (
            "California law governs. The parties consent to exclusive jurisdiction of "
            "state and federal courts in San Francisco County, California."
        ),
        "source_document": EMPLOYMENT,
        "expected_source_chunks": ["Section 9 – Governing Law"],
        "category": "governing_law",
        "type": "single_document",
    },

    # ── Master Service Agreement: CloudBase / Meridian ────────────────────

    {
        "id": "msa_001",
        "question": "Who are the parties to the CloudBase Master Service Agreement?",
        "expected_answer": (
            "CloudBase Technologies Inc. (Service Provider) and Meridian Financial Group LLC (Client)."
        ),
        "source_document": MSA_CLOUDBASE,
        "expected_source_chunks": ["Preamble / opening paragraph"],
        "category": "parties",
        "type": "single_document",
    },
    {
        "id": "msa_002",
        "question": "What is the liability cap in the CloudBase MSA?",
        "expected_answer": (
            "Each party's aggregate liability shall not exceed the greater of (a) "
            "$500,000 or (b) the total fees paid by Client in the twelve (12) months "
            "preceding the claim."
        ),
        "source_document": MSA_CLOUDBASE,
        "expected_source_chunks": ["Section 6.1 – Cap"],
        "category": "liability_cap",
        "type": "single_document",
    },
    {
        "id": "msa_003",
        "question": "What are the termination notice requirements in the CloudBase MSA?",
        "expected_answer": (
            "Either party may terminate for convenience upon ninety (90) days prior "
            "written notice. Termination for cause requires notice of material breach "
            "and a thirty (30) day cure period."
        ),
        "source_document": MSA_CLOUDBASE,
        "expected_source_chunks": ["Section 8 – Termination"],
        "category": "termination_notice",
        "type": "single_document",
    },
    {
        "id": "msa_004",
        "question": "How does the CloudBase MSA renew, and what notice is required to prevent renewal?",
        "expected_answer": (
            "The Agreement auto-renews for successive one-year periods. Either party "
            "must provide written notice of non-renewal at least ninety (90) days "
            "before the end of the then-current term to prevent renewal."
        ),
        "source_document": MSA_CLOUDBASE,
        "expected_source_chunks": ["Section 2.2 – Renewal"],
        "category": "renewal_terms",
        "type": "single_document",
    },
    {
        "id": "msa_005",
        "question": "What are the indemnification obligations of CloudBase Technologies under the MSA?",
        "expected_answer": (
            "CloudBase shall indemnify, defend, and hold harmless Meridian from any "
            "third-party claims arising from CloudBase's gross negligence, wilful "
            "misconduct, or infringement of third-party intellectual property rights."
        ),
        "source_document": MSA_CLOUDBASE,
        "expected_source_chunks": ["Section 7.1 – By Service Provider"],
        "category": "indemnification",
        "type": "single_document",
    },
    {
        "id": "msa_006",
        "question": "What governing law and dispute resolution mechanism applies to the CloudBase MSA?",
        "expected_answer": (
            "New York law governs. Disputes are resolved by binding arbitration under "
            "the American Arbitration Association in New York City, though either party "
            "may seek injunctive relief in court."
        ),
        "source_document": MSA_CLOUDBASE,
        "expected_source_chunks": ["Section 9 – Governing Law and Dispute Resolution"],
        "category": "governing_law",
        "type": "single_document",
    },

    # ── Independent Contractor Agreement: NovaBuild / DataViz ─────────────

    {
        "id": "ic_001",
        "question": "What is the termination notice period in the DataViz Consulting contractor agreement?",
        "expected_answer": (
            "Either party may terminate for convenience upon fourteen (14) days prior "
            "written notice. Termination for cause is immediate upon written notice."
        ),
        "source_document": CONTRACTOR_DATAVIZ,
        "expected_source_chunks": ["Section 8 – Termination"],
        "category": "termination_notice",
        "type": "single_document",
    },
    {
        "id": "ic_002",
        "question": "How long does the confidentiality obligation last for DataViz Consulting after contract end?",
        "expected_answer": "Two (2) years following the termination of the Agreement.",
        "source_document": CONTRACTOR_DATAVIZ,
        "expected_source_chunks": ["Section 5.2 – Duration"],
        "category": "nda_duration",
        "type": "single_document",
    },
    {
        "id": "ic_003",
        "question": "What non-compete restrictions apply to DataViz Consulting after the contract ends?",
        "expected_answer": (
            "For six (6) months post-termination, DataViz may not directly or indirectly "
            "provide data visualization or business intelligence services to any direct "
            "competitor of NovaBuild within the State of Texas."
        ),
        "source_document": CONTRACTOR_DATAVIZ,
        "expected_source_chunks": ["Section 6.1 – Non-Compete"],
        "category": "non_compete",
        "type": "single_document",
    },
    {
        "id": "ic_004",
        "question": "What is the hourly rate for DataViz Consulting under the NovaBuild agreement?",
        "expected_answer": "Two Hundred Fifty Dollars ($250) per hour.",
        "source_document": CONTRACTOR_DATAVIZ,
        "expected_source_chunks": ["Section 3 – Compensation"],
        "category": "compensation",
        "type": "single_document",
    },
    {
        "id": "ic_005",
        "question": "Which state's law governs the NovaBuild / DataViz contractor agreement?",
        "expected_answer": (
            "Texas law governs. Disputes are brought exclusively in state and federal "
            "courts in Travis County, Texas."
        ),
        "source_document": CONTRACTOR_DATAVIZ,
        "expected_source_chunks": ["Section 11 – Governing Law"],
        "category": "governing_law",
        "type": "single_document",
    },

    # ── Software License Agreement: SecureStack / Pinnacle ─────────────────

    {
        "id": "sl_001",
        "question": "What is the liability cap in the SecureStack software license agreement?",
        "expected_answer": (
            "SecureStack's aggregate liability shall not exceed One Hundred Thousand "
            "Dollars ($100,000)."
        ),
        "source_document": SOFTWARE_LICENSE,
        "expected_source_chunks": ["Section 7.1 – Cap"],
        "category": "liability_cap",
        "type": "single_document",
    },
    {
        "id": "sl_002",
        "question": "How does the SecureStack license renew, and how much notice is required to cancel?",
        "expected_answer": (
            "The Agreement auto-renews annually. Either party must provide written "
            "notice of non-renewal at least sixty (60) days before the end of the "
            "then-current term. Fees may increase by up to 5% upon renewal with "
            "sixty (60) days' advance notice."
        ),
        "source_document": SOFTWARE_LICENSE,
        "expected_source_chunks": ["Section 2.2 – Renewal"],
        "category": "renewal_terms",
        "type": "single_document",
    },
    {
        "id": "sl_003",
        "question": "What does SecureStack indemnify Pinnacle against under the software license?",
        "expected_answer": (
            "SecureStack shall indemnify Pinnacle from any third-party claim alleging "
            "that the Software, as delivered, infringes any U.S. patent, copyright, "
            "trademark, or trade secret, provided Pinnacle promptly notifies SecureStack "
            "and cooperates in the defence."
        ),
        "source_document": SOFTWARE_LICENSE,
        "expected_source_chunks": ["Section 8.1 – By Licensor"],
        "category": "indemnification",
        "type": "single_document",
    },
    {
        "id": "sl_004",
        "question": "What is the effective date and initial term of the SecureStack license agreement?",
        "expected_answer": (
            "Effective Date is January 1, 2024. The Initial Term is one (1) year, "
            "expiring on December 31, 2024."
        ),
        "source_document": SOFTWARE_LICENSE,
        "expected_source_chunks": ["Section 2.1 – Initial Term", "Preamble"],
        "category": "effective_date",
        "type": "single_document",
    },
    {
        "id": "sl_005",
        "question": "Which state's law governs the SecureStack software license agreement?",
        "expected_answer": (
            "Washington state law governs, excluding its conflict of laws rules. "
            "Legal actions must be brought in state or federal courts in King County, Washington."
        ),
        "source_document": SOFTWARE_LICENSE,
        "expected_source_chunks": ["Section 10 – Governing Law"],
        "category": "governing_law",
        "type": "single_document",
    },

    # ── SLA: Nexus Infrastructure / Brightfield ────────────────────────────

    {
        "id": "sla_001",
        "question": "What is the liability cap in the Nexus Infrastructure SLA?",
        "expected_answer": (
            "Provider's aggregate liability shall not exceed Two Hundred Fifty Thousand "
            "Dollars ($250,000) in any twelve (12) month period."
        ),
        "source_document": SLA_NEXUS,
        "expected_source_chunks": ["Section 5.1 – Cap"],
        "category": "liability_cap",
        "type": "single_document",
    },
    {
        "id": "sla_002",
        "question": "What is the termination notice period for convenience under the Nexus SLA?",
        "expected_answer": "Either party may terminate for convenience upon sixty (60) days prior written notice.",
        "source_document": SLA_NEXUS,
        "expected_source_chunks": ["Section 7.1 – Termination for Convenience"],
        "category": "termination_notice",
        "type": "single_document",
    },
    {
        "id": "sla_003",
        "question": "How long does the Nexus SLA automatically renew for, and what notice prevents renewal?",
        "expected_answer": (
            "After the two-year Initial Term, the Agreement auto-renews for successive "
            "one-year periods. Either party must give at least one hundred twenty (120) "
            "days written notice before the end of the then-current term to prevent renewal."
        ),
        "source_document": SLA_NEXUS,
        "expected_source_chunks": ["Section 2.2 – Renewal"],
        "category": "renewal_terms",
        "type": "single_document",
    },
    {
        "id": "sla_004",
        "question": "What is the indemnification obligation of Nexus Infrastructure under the SLA?",
        "expected_answer": (
            "Nexus shall indemnify and hold harmless Brightfield from third-party claims "
            "arising from Nexus's wilful misconduct or gross negligence in connection "
            "with the Services."
        ),
        "source_document": SLA_NEXUS,
        "expected_source_chunks": ["Section 6.1 – By Provider"],
        "category": "indemnification",
        "type": "single_document",
    },
    {
        "id": "sla_005",
        "question": "What confidentiality duration applies under the Nexus SLA?",
        "expected_answer": (
            "Confidentiality obligations survive for four (4) years following the "
            "expiration or termination of the Agreement."
        ),
        "source_document": SLA_NEXUS,
        "expected_source_chunks": ["Section 4 – Confidentiality"],
        "category": "nda_duration",
        "type": "single_document",
    },
    {
        "id": "sla_006",
        "question": "Which state's law governs the Nexus Infrastructure SLA?",
        "expected_answer": (
            "Massachusetts law governs. The parties consent to exclusive jurisdiction "
            "of state and federal courts in Suffolk County, Massachusetts."
        ),
        "source_document": SLA_NEXUS,
        "expected_source_chunks": ["Section 9 – Governing Law"],
        "category": "governing_law",
        "type": "single_document",
    },
]

# ── Cross-document comparison cases ───────────────────────────────────────

cross_document_cases = [
    {
        "id": "cross_001",
        "question": (
            "Which contract has the longest termination notice period for convenience — "
            "the CloudBase MSA, the Nexus SLA, or the DataViz contractor agreement?"
        ),
        "expected_answer": (
            "The CloudBase MSA and the Nexus SLA are tied for the longest at ninety (90) "
            "days and sixty (60) days respectively, with the DataViz contractor agreement "
            "requiring the shortest notice at fourteen (14) days. "
            "Ranking: CloudBase MSA (90 days) > Nexus SLA (60 days) > DataViz agreement (14 days)."
        ),
        "source_document": [MSA_CLOUDBASE, SLA_NEXUS, CONTRACTOR_DATAVIZ],
        "expected_source_chunks": [
            "MSA Section 8.1",
            "SLA Section 7.1",
            "Contractor Agreement Section 8.1",
        ],
        "category": "termination_notice",
        "type": "cross_document",
    },
    {
        "id": "cross_002",
        "question": (
            "Which contract has the higher liability cap — the CloudBase MSA or the "
            "SecureStack software license agreement?"
        ),
        "expected_answer": (
            "The CloudBase MSA has the higher cap: the greater of $500,000 or 12 months "
            "of fees paid. The SecureStack license caps liability at a fixed $100,000. "
            "The CloudBase cap is therefore at least five times larger."
        ),
        "source_document": [MSA_CLOUDBASE, SOFTWARE_LICENSE],
        "expected_source_chunks": [
            "MSA Section 6.1 – Cap",
            "Software License Section 7.1 – Cap",
        ],
        "category": "liability_cap",
        "type": "cross_document",
    },
    {
        "id": "cross_003",
        "question": (
            "Which agreements impose a post-termination non-compete obligation, "
            "and which has the longer restricted period?"
        ),
        "expected_answer": (
            "Two agreements contain non-compete clauses. The Apex Technologies employment "
            "agreement restricts the employee for twelve (12) months. The DataViz contractor "
            "agreement restricts DataViz Consulting for six (6) months. The employment "
            "agreement has the longer non-compete period."
        ),
        "source_document": [EMPLOYMENT, CONTRACTOR_DATAVIZ],
        "expected_source_chunks": [
            "Employment Agreement Section 6.1",
            "Contractor Agreement Section 6.1",
        ],
        "category": "non_compete",
        "type": "cross_document",
    },
    {
        "id": "cross_004",
        "question": (
            "Across all six contracts, which has the longest post-termination "
            "confidentiality obligation?"
        ),
        "expected_answer": (
            "The TechCorp NDA has the longest confidentiality obligation: five (5) years "
            "from the date of disclosure of each item of Confidential Information. "
            "For comparison: Nexus SLA — 4 years; Apex Employment — 3 years (non-trade-secret) "
            "/ indefinite for trade secrets; CloudBase MSA — 3 years; "
            "SecureStack License — 2 years; DataViz Contractor — 2 years."
        ),
        "source_document": [
            NDA_TECHCORP, SLA_NEXUS, EMPLOYMENT,
            MSA_CLOUDBASE, SOFTWARE_LICENSE, CONTRACTOR_DATAVIZ,
        ],
        "expected_source_chunks": [
            "NDA Section 3",
            "SLA Section 4",
            "Employment Section 5.2",
            "MSA Section 4",
            "Software License Section 5",
            "Contractor Agreement Section 5.2",
        ],
        "category": "nda_duration",
        "type": "cross_document",
    },
    {
        "id": "cross_005",
        "question": (
            "Which contracts require the longest advance notice to prevent automatic renewal — "
            "the CloudBase MSA, the SecureStack license, or the Nexus SLA?"
        ),
        "expected_answer": (
            "The Nexus SLA requires the longest notice to prevent renewal: one hundred "
            "twenty (120) days. The CloudBase MSA requires ninety (90) days. "
            "The SecureStack license requires the shortest at sixty (60) days. "
            "Ranking: Nexus SLA (120 days) > CloudBase MSA (90 days) > SecureStack License (60 days)."
        ),
        "source_document": [MSA_CLOUDBASE, SOFTWARE_LICENSE, SLA_NEXUS],
        "expected_source_chunks": [
            "MSA Section 2.2 – Renewal",
            "Software License Section 2.2 – Renewal",
            "SLA Section 2.2 – Renewal",
        ],
        "category": "renewal_terms",
        "type": "cross_document",
    },
]

# ── Assemble and write ─────────────────────────────────────────────────────

def build_dataset():
    all_cases = single_document_cases + cross_document_cases

    dataset = {
        "metadata": {
            "description": "Golden Q&A dataset for Contract Intelligence Assistant evaluation",
            "version": "1.0",
            "total_cases": len(all_cases),
            "single_document_cases": len(single_document_cases),
            "cross_document_cases": len(cross_document_cases),
            "contracts_covered": [
                NDA_TECHCORP,
                EMPLOYMENT,
                MSA_CLOUDBASE,
                CONTRACTOR_DATAVIZ,
                SOFTWARE_LICENSE,
                SLA_NEXUS,
            ],
            "categories": [
                "parties",
                "effective_date",
                "termination_notice",
                "nda_duration",
                "governing_law",
                "liability_cap",
                "indemnification",
                "non_compete",
                "renewal_terms",
                "severance",
                "compensation",
                "purpose",
            ],
        },
        "cases": all_cases,
    }

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"Written {len(all_cases)} cases to {OUTPUT_PATH}")
    print(f"  Single-document : {len(single_document_cases)}")
    print(f"  Cross-document  : {len(cross_document_cases)}")

    # Print category breakdown
    from collections import Counter
    cats = Counter(c["category"] for c in all_cases)
    print("\nCategory breakdown:")
    for cat, count in sorted(cats.items()):
        print(f"  {cat:<25} {count}")


if __name__ == "__main__":
    build_dataset()
