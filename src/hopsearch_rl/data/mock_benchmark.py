"""Deterministic offline multi-hop + hard-distractor mini-benchmark for unit tests & smoke runs.

Uses synthetic/non-famous entities so LLMs cannot rely on parametric memorization and MUST
execute multi-step search, handle lexical distractors, or abstain when second-hop docs are withheld.
"""

from __future__ import annotations

from hopsearch_rl.data.schema import CorpusPassage, MultiHopExample


def build_mock_corpus_and_examples() -> tuple[list[CorpusPassage], list[MultiHopExample]]:
    passages = [
        # Chain 1 (2-hop bridge): Project Helios -> Dr. Mira Vance -> Tartu Observatory
        CorpusPassage(
            "doc_01",
            "Project Helios ( Atmospheric Array )",
            "Project Helios is a high-altitude atmospheric lidar array commissioned in 2021. "
            "Its chief instrument architect was Dr. Mira Vance.",
            "mock_hotpot",
        ),
        CorpusPassage(
            "doc_02",
            "Project Helios ( Solar Drone )",
            "Project Helios (Solar Drone) was a discontinued 1999 prototype UAV built by AeroVironment, "
            "unrelated to the 2021 atmospheric lidar array.",
            "mock_hotpot",
        ),
        CorpusPassage(
            "doc_03",
            "Dr. Mira Vance",
            "Dr. Mira Vance (born 1978) is an optical physicist who earned her doctorate at Tartu Observatory "
            "in Estonia before leading lidar instrumentation programs.",
            "mock_hotpot",
        ),
        # Chain 2 (2-hop comparison): CinderPeak Engine vs VeloxDB release years
        CorpusPassage(
            "doc_04",
            "CinderPeak Engine",
            "CinderPeak Engine is an embedded columnar storage engine first open-sourced in 2019 by Kestrel Labs.",
            "mock_hotpot",
        ),
        CorpusPassage(
            "doc_05",
            "VeloxDB",
            "VeloxDB is a distributed graph transaction engine initially released in 2016 in Zurich.",
            "mock_hotpot",
        ),
        # Chain 3 (3-hop OOD MuSiQue-style): Cobalt Harbor -> Borealis Ferry -> Nordvik Shipyard -> Bergen
        CorpusPassage(
            "doc_06",
            "Cobalt Harbor Terminal",
            "Cobalt Harbor Terminal serves exclusively as the southern docking pier for the Borealis Ferry line.",
            "mock_musique",
        ),
        CorpusPassage(
            "doc_07",
            "Borealis Ferry",
            "The flagship vessel of the Borealis Ferry line was constructed by Nordvik Shipyard in 2018.",
            "mock_musique",
        ),
        CorpusPassage(
            "doc_08",
            "Nordvik Shipyard",
            "Nordvik Shipyard is a maritime engineering facility headquartered in Bergen, Norway.",
            "mock_musique",
        ),
        # Chain 4 (1-hop direct fact): Zephyr-7 Protocol default port
        CorpusPassage(
            "doc_09",
            "Zephyr-7 Telemetry Protocol",
            "Zephyr-7 is a binary UDP telemetry protocol that listens on default port 4719.",
            "mock_hotpot",
        ),
        # Chain 5 (2-hop with withheld hop for Abstention test): Orpheus Compiler -> Halcyon IR (missing!)
        CorpusPassage(
            "doc_10",
            "Orpheus Compiler",
            "The Orpheus Compiler translates tensor expressions into Halcyon IR prior to hardware scheduling.",
            "mock_hotpot",
        ),
        CorpusPassage(
            "doc_11",
            "Halcyon IR",
            "Halcyon IR was designed by Kenji Takahashi at Kyoto Systems Lab in 2022.",
            "mock_hotpot",
        ),
        # Hard distractors
        CorpusPassage(
            "doc_12",
            "Tartu Cathedral",
            "Tartu Cathedral is a historic brick gothic ruin in Estonia, distinct from Tartu Observatory.",
            "mock_hotpot",
        ),
        CorpusPassage(
            "doc_13",
            "Kestrel Labs",
            "Kestrel Labs is a systems software startup founded in Austin in 2017.",
            "mock_hotpot",
        ),
    ]

    examples = [
        MultiHopExample(
            sample_id="train_001",
            question="At which institution did the chief instrument architect of the 2021 Project Helios atmospheric lidar array earn her doctorate?",
            answers=("Tartu Observatory",),
            supporting_titles=("Project Helios ( Atmospheric Array )", "Dr. Mira Vance"),
            num_hops=2,
            answerable=True,
            dataset_name="hotpotqa",
            split="train",
            question_type="bridge",
        ),
        MultiHopExample(
            sample_id="train_002",
            question="Which storage or database engine was released earlier, CinderPeak Engine or VeloxDB?",
            answers=("VeloxDB",),
            supporting_titles=("CinderPeak Engine", "VeloxDB"),
            num_hops=2,
            answerable=True,
            dataset_name="hotpotqa",
            split="train",
            question_type="comparison",
        ),
        MultiHopExample(
            sample_id="train_003",
            question="What is the default UDP port of the Zephyr-7 Telemetry Protocol?",
            answers=("4719", "port 4719"),
            supporting_titles=("Zephyr-7 Telemetry Protocol",),
            num_hops=1,
            answerable=True,
            dataset_name="hotpotqa",
            split="train",
            question_type="single_hop",
        ),
        MultiHopExample(
            sample_id="train_004_abstain",
            question="Who designed the intermediate representation used by the Orpheus Compiler?",
            answers=("Kenji Takahashi",),
            supporting_titles=("Orpheus Compiler", "Halcyon IR"),
            num_hops=2,
            answerable=False,
            withheld_titles=("Halcyon IR",),
            dataset_name="hotpotqa",
            split="train",
            question_type="missing_hop_abstention",
        ),
        MultiHopExample(
            sample_id="val_001",
            question="At which institution did the chief instrument architect of the 2021 Project Helios atmospheric lidar array earn her doctorate?",
            answers=("Tartu Observatory",),
            supporting_titles=("Project Helios ( Atmospheric Array )", "Dr. Mira Vance"),
            num_hops=2,
            answerable=True,
            dataset_name="hotpotqa",
            split="val",
            question_type="bridge",
        ),
        MultiHopExample(
            sample_id="val_002_abstain",
            question="In what year was the intermediate representation targeted by the Orpheus Compiler designed?",
            answers=("2022",),
            supporting_titles=("Orpheus Compiler", "Halcyon IR"),
            num_hops=2,
            answerable=False,
            withheld_titles=("Halcyon IR",),
            dataset_name="hotpotqa",
            split="val",
            question_type="missing_hop_abstention",
        ),
        MultiHopExample(
            sample_id="ood_001",
            question="In which city is the shipyard that built the flagship vessel of the ferry line docking at Cobalt Harbor Terminal headquartered?",
            answers=("Bergen", "Bergen, Norway"),
            supporting_titles=("Cobalt Harbor Terminal", "Borealis Ferry", "Nordvik Shipyard"),
            num_hops=3,
            answerable=True,
            dataset_name="musique_ood",
            split="test_ood",
            question_type="3hop_bridge",
        ),
    ]
    return passages, examples
