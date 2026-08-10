from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class Taxonomy:
    broad_classes: List[str]
    orig2broad: Dict[str, str]
    subclass_id2name: List[str]
    hierarchy_level_names: List[str] = field(default_factory=list)
    broad2hierarchy_path: Dict[str, List[str]] = field(default_factory=dict)

    @property
    def num_classes(self) -> int:
        return len(self.broad_classes)

    @property
    def broad2id(self) -> Dict[str, int]:
        return {c: i for i, c in enumerate(self.broad_classes)}

    @property
    def id2broad_id(self) -> Dict[int, int]:
        b2id = self.broad2id
        return {i: b2id[self.orig2broad[name]] for i, name in enumerate(self.subclass_id2name)}

    @property
    def hierarchy_depth(self) -> int:
        return len(self.hierarchy_level_specs())

    def hierarchy_level_specs(self) -> List[Dict]:
        raw_paths: Dict[str, List[str]] = {}
        for broad in self.broad_classes:
            p = self.broad2hierarchy_path.get(broad)
            raw_paths[broad] = list(p) if p else [broad]

        depth = max((len(v) for v in raw_paths.values()), default=1)
        paths: Dict[str, List[str]] = {}
        for broad, path in raw_paths.items():
            if len(path) < depth:
                path = path + [path[-1]] * (depth - len(path))
            paths[broad] = path

        names = list(self.hierarchy_level_names)
        if len(names) < depth:
            names += [f"level_{i + 1}" for i in range(len(names), depth)]
        names = names[:depth]

        out: List[Dict] = []
        for li in range(depth):
            node_names: List[str] = []
            broad_to_node: Dict[str, int] = {}
            for broad in self.broad_classes:
                node = paths[broad][li]
                if node not in node_names:
                    node_names.append(node)
                broad_to_node[broad] = node_names.index(node)
            out.append(
                {
                    "level_index": li,
                    "level_name": names[li],
                    "node_names": node_names,
                    "broad_to_node": broad_to_node,
                }
            )
        return out


def _ordered_unique(items: List[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for item in items:
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out


def _make_taxonomy(
    *,
    broad_classes: List[str],
    orig2broad: Dict[str, str],
    subclass_id2name: List[str],
    hierarchy_level_names: List[str],
    broad2hierarchy_path: Dict[str, List[str]],
) -> Taxonomy:
    missing = sorted(set(subclass_id2name) - set(orig2broad))
    if missing:
        raise ValueError(f"orig2broad is missing source labels: {missing}")
    return Taxonomy(
        broad_classes=list(broad_classes),
        orig2broad=dict(orig2broad),
        subclass_id2name=list(subclass_id2name),
        hierarchy_level_names=list(hierarchy_level_names),
        broad2hierarchy_path={k: list(v) for k, v in broad2hierarchy_path.items()},
    )


LEGACY_SUBCLASS_ID2NAME = [
    "SN Ia",
    "SN Ib",
    "SN Ic",
    "SN II",
    "SN IIP",
    "SN IIn",
    "SN IIb",
    "Cataclysmic",
    "AGN",
    "Tidal Disruption Event",
]


DEFAULT_TAXONOMY = _make_taxonomy(
    broad_classes=["SNI", "SNII", "CV", "AGN", "TDE"],
    orig2broad={
        "SN Ia": "SNI",
        "SN Ib": "SNI",
        "SN Ic": "SNI",
        "SN II": "SNII",
        "SN IIP": "SNII",
        "SN IIn": "SNII",
        "SN IIb": "SNII",
        "Cataclysmic": "CV",
        "AGN": "AGN",
        "Tidal Disruption Event": "TDE",
    },
    subclass_id2name=LEGACY_SUBCLASS_ID2NAME,
    hierarchy_level_names=["domain", "family", "class"],
    broad2hierarchy_path={
        "SNI": ["Transient", "SN", "SNI"],
        "SNII": ["Transient", "SN", "SNII"],
        "TDE": ["Transient", "TDE", "TDE"],
        "AGN": ["Variable", "AGN", "AGN"],
        "CV": ["Variable", "CV", "CV"],
    },
)


PHOTOID_SN5_TAXONOMY = _make_taxonomy(
    broad_classes=["SNIa", "CCSN", "CV", "AGN", "TDE"],
    orig2broad={
        "SN Ia": "SNIa",
        "SN Ib": "CCSN",
        "SN Ic": "CCSN",
        "SN II": "CCSN",
        "SN IIP": "CCSN",
        "SN IIn": "CCSN",
        "SN IIb": "CCSN",
        "Cataclysmic": "CV",
        "AGN": "AGN",
        "Tidal Disruption Event": "TDE",
    },
    subclass_id2name=LEGACY_SUBCLASS_ID2NAME,
    hierarchy_level_names=["domain", "family", "class"],
    broad2hierarchy_path={
        "SNIa": ["Transient", "SN", "SNIa"],
        "CCSN": ["Transient", "SN", "CCSN"],
        "TDE": ["Transient", "TDE", "TDE"],
        "AGN": ["Variable", "AGN", "AGN"],
        "CV": ["Variable", "CV", "CV"],
    },
)


PHOTOID_SN6_TAXONOMY = _make_taxonomy(
    broad_classes=["SNIa", "SESN", "HRichCCSN", "CV", "AGN", "TDE"],
    orig2broad={
        "SN Ia": "SNIa",
        "SN Ib": "SESN",
        "SN Ic": "SESN",
        "SN II": "HRichCCSN",
        "SN IIP": "HRichCCSN",
        "SN IIn": "HRichCCSN",
        "SN IIb": "SESN",
        "Cataclysmic": "CV",
        "AGN": "AGN",
        "Tidal Disruption Event": "TDE",
    },
    subclass_id2name=LEGACY_SUBCLASS_ID2NAME,
    hierarchy_level_names=["domain", "family", "class"],
    broad2hierarchy_path={
        "SNIa": ["Transient", "SN", "SNIa"],
        "SESN": ["Transient", "SN", "SESN"],
        "HRichCCSN": ["Transient", "SN", "HRichCCSN"],
        "TDE": ["Transient", "TDE", "TDE"],
        "AGN": ["Variable", "AGN", "AGN"],
        "CV": ["Variable", "CV", "CV"],
    },
)


TRANSIENT_VARIABLE_5C_TAXONOMY = _make_taxonomy(
    broad_classes=["SNI", "SNII", "TDE", "AGN", "CV"],
    orig2broad={
        "SN Ia": "SNI",
        "SN Ib": "SNI",
        "SN Ic": "SNI",
        "SN II": "SNII",
        "SN IIP": "SNII",
        "SN IIn": "SNII",
        "SN IIb": "SNII",
        "Cataclysmic": "CV",
        "AGN": "AGN",
        "Tidal Disruption Event": "TDE",
    },
    subclass_id2name=LEGACY_SUBCLASS_ID2NAME,
    hierarchy_level_names=["domain", "family", "class"],
    broad2hierarchy_path={
        "SNI": ["Transient", "SN", "SNI"],
        "SNII": ["Transient", "SN", "SNII"],
        "TDE": ["Transient", "TDE", "TDE"],
        "AGN": ["Variable", "AGN", "AGN"],
        "CV": ["Variable", "CV", "CV"],
    },
)


TRANSIENT_VARIABLE_4C_TAXONOMY = _make_taxonomy(
    broad_classes=["SN", "TDE", "AGN", "CV"],
    orig2broad={
        "SN Ia": "SN",
        "SN Ib": "SN",
        "SN Ic": "SN",
        "SN II": "SN",
        "SN IIP": "SN",
        "SN IIn": "SN",
        "SN IIb": "SN",
        "Cataclysmic": "CV",
        "AGN": "AGN",
        "Tidal Disruption Event": "TDE",
    },
    subclass_id2name=LEGACY_SUBCLASS_ID2NAME,
    hierarchy_level_names=["domain", "family", "class"],
    broad2hierarchy_path={
        "SN": ["Transient", "SN", "SN"],
        "TDE": ["Transient", "TDE", "TDE"],
        "AGN": ["Variable", "AGN", "AGN"],
        "CV": ["Variable", "CV", "CV"],
    },
)


# --------------------------------------------------------------------------- #
# Felipe "scheme A" 5-class taxonomy.
#
# The split manifests in data_ztf_preprocessed/splits_optionA_min200 already
# carry BROAD integer labels in [0, 4] (column `label`) with `label_str` in
# {AGN_like, CCSN, CV_Nova, SN_Ia, Stellar}. So here the "subclass" space *is*
# the broad space: subclass_id2name == broad_classes and orig2broad is identity,
# which makes Taxonomy.id2broad_id the identity map {0:0, ..., 4:4}. That is
# exactly what AlertStreamFusionDataset._label_for_row needs -- it passes the
# manifest label through id2broad_id.get(raw, raw), so an identity map leaves the
# already-broad 0..4 labels untouched.
#
# IMPORTANT: the broad_classes ORDER below must match the integer encoding used
# when the splits were written (0=AGN_like, 1=CCSN, 2=CV_Nova, 3=SN_Ia,
# 4=Stellar). Confirmed against splits_optionA_min200/manifest_train.csv.
SCHEME_A_5C_BROAD = ["AGN_like", "CCSN", "CV_Nova", "SN_Ia", "Stellar"]

SCHEME_A_5C_TAXONOMY = _make_taxonomy(
    broad_classes=list(SCHEME_A_5C_BROAD),
    orig2broad={name: name for name in SCHEME_A_5C_BROAD},
    subclass_id2name=list(SCHEME_A_5C_BROAD),
    hierarchy_level_names=["domain", "family", "class"],
    broad2hierarchy_path={
        "AGN_like": ["Variable", "NuclearVariable", "AGN_like"],
        "CV_Nova": ["Variable", "StellarVariable", "CV_Nova"],
        "Stellar": ["Variable", "StellarVariable", "Stellar"],
        "SN_Ia": ["Transient", "Supernova", "SN_Ia"],
        "CCSN": ["Transient", "Supernova", "CCSN"],
    },
)


MM_NUCLEAR_AGN_SOURCES = [
    "AGN",
    "QSO",
    "Blazar",
    "BL Lac",
    "Seyfert",
    "Galactic Nuclei",
]
MM_ACCRETOR_SOURCES = [
    "Cataclysmic",
    "AM CVn",
    "Novae",
    "Classical Nova",
    "Nova-like",
    "Polars",
    "U Gem",
    "Recurrent Nova",
]
MM_STELLAR_VARIABLE_SOURCES = [
    "Stellar variable",
    "LPV",
    "RR Lyrae",
    "YSO",
    "S Doradus",
    "Cepheid",
    "Eclipsing",
    "Algol",
    "Anomolous",
    "Pulsating",
    "Semiregular",
    "UV Ceti",
    "FU Ori",
    "Mira",
    "Pulsar",
    "X-Ray Burster",
    "Solar System Object",
    "microlensing",
    "gravitational lensing",
]
PROD8_NOTEBOOK_IGNORED_OTHER_STELLAR_SOURCES = {
    "Solar System Object",
    "microlensing",
    "gravitational lensing",
}
MM_TDE_SOURCES = ["Tidal Disruption Event"]
MM_SNIA_NORMAL_SOURCES = ["SN Ia", "SN Ia-norm"]
MM_SNIA_LUMINOUS_SOURCES = ["SN Ia-91T", "SN Ia-03fg"]
MM_SNIA_FAST_SOURCES = ["SN Ia-91bg"]
MM_SNIA_PEC_SOURCES = ["SN Ia-02cx", "SN Ia-18byg", "SN Ia-CSM", "SN Ia-pec"]
MM_SNIB_SOURCES = ["SN Ib", "SN Ib-norm", "SN Ib-p", "SN Ib-pec", "SN Ib/c", "SN Ibn", "SN Icn"]
MM_SNIC_SOURCES = ["SN Ic", "SN Ic-norm"]
MM_SNICBL_SOURCES = ["SN Ic-BL"]
MM_SNIIb_SOURCES = ["SN IIb"]
MM_HRICH_SNII_SOURCES = ["SN II", "SN II-norm", "SN II-pec", "SN IIL", "SN IIP"]
MM_SNIIN_SOURCES = ["SN IIn"]
MM_SLSN_SOURCES = ["SLSN-I", "SLSN-II", "SN Ic-SLSN", "SN Ic.5-SLSN"]
MM_UNRESOLVED_SN_SOURCES = ["SN", "SN I", "SN Ca-rich"]
MM_SNIA_ALL_SOURCES = _ordered_unique(
    MM_SNIA_NORMAL_SOURCES
    + MM_SNIA_LUMINOUS_SOURCES
    + MM_SNIA_FAST_SOURCES
    + MM_SNIA_PEC_SOURCES
)
MM_SESN_ALL_SOURCES = _ordered_unique(
    MM_SNIB_SOURCES
    + MM_SNIC_SOURCES
    + MM_SNICBL_SOURCES
    + MM_SNIIb_SOURCES
)
MM_SESN_CORE_SOURCES = _ordered_unique(
    MM_SNIB_SOURCES
    + MM_SNIC_SOURCES
    + MM_SNICBL_SOURCES
)
MM_HRICH_ALL_SOURCES = _ordered_unique(
    MM_HRICH_SNII_SOURCES
    + MM_SNIIN_SOURCES
)

MM_15C_SOURCES = _ordered_unique(
    MM_NUCLEAR_AGN_SOURCES
    + MM_ACCRETOR_SOURCES
    + MM_STELLAR_VARIABLE_SOURCES
    + MM_TDE_SOURCES
    + MM_SNIA_NORMAL_SOURCES
    + MM_SNIA_LUMINOUS_SOURCES
    + MM_SNIA_FAST_SOURCES
    + MM_SNIA_PEC_SOURCES
    + MM_SNIB_SOURCES
    + MM_SNIC_SOURCES
    + MM_SNICBL_SOURCES
    + MM_SNIIb_SOURCES
    + MM_HRICH_SNII_SOURCES
    + MM_SNIIN_SOURCES
    + MM_SLSN_SOURCES
    + MM_UNRESOLVED_SN_SOURCES
)

MM_17C_SOURCES = list(MM_15C_SOURCES)


ASTRO_MULTIMODAL_15C_TAXONOMY = _make_taxonomy(
    broad_classes=[
        "AGN",
        "QSOlike",
        "CVLike",
        "StellarVariable",
        "TDE",
        "SNIaNormal",
        "SNIaPeculiar",
        "SNIbFamily",
        "SNIcFamily",
        "SNIcBL",
        "SNIIb",
        "SNIIPlateau",
        "SNIIn",
        "SLSN",
        "UnresolvedSN",
    ],
    orig2broad={
        **{name: "AGN" for name in ["AGN"]},
        **{name: "QSOlike" for name in ["QSO", "Blazar", "BL Lac", "Seyfert", "Galactic Nuclei"]},
        **{name: "CVLike" for name in MM_ACCRETOR_SOURCES},
        **{name: "StellarVariable" for name in MM_STELLAR_VARIABLE_SOURCES},
        **{name: "TDE" for name in MM_TDE_SOURCES},
        **{name: "SNIaNormal" for name in MM_SNIA_NORMAL_SOURCES},
        **{
            name: "SNIaPeculiar"
            for name in MM_SNIA_LUMINOUS_SOURCES + MM_SNIA_FAST_SOURCES + MM_SNIA_PEC_SOURCES
        },
        **{name: "SNIbFamily" for name in MM_SNIB_SOURCES},
        **{name: "SNIcFamily" for name in MM_SNIC_SOURCES},
        **{name: "SNIcBL" for name in MM_SNICBL_SOURCES},
        **{name: "SNIIb" for name in MM_SNIIb_SOURCES},
        **{name: "SNIIPlateau" for name in MM_HRICH_SNII_SOURCES},
        **{name: "SNIIn" for name in MM_SNIIN_SOURCES},
        **{name: "SLSN" for name in MM_SLSN_SOURCES},
        **{name: "UnresolvedSN" for name in MM_UNRESOLVED_SN_SOURCES},
    },
    subclass_id2name=MM_15C_SOURCES,
    hierarchy_level_names=["domain", "family", "subfamily", "class"],
    broad2hierarchy_path={
        "AGN": ["Variable", "NuclearVariable", "AGNFamily", "AGN"],
        "QSOlike": ["Variable", "NuclearVariable", "AGNFamily", "QSOlike"],
        "CVLike": ["Variable", "StellarVariable", "AccretorVariable", "CVLike"],
        "StellarVariable": ["Variable", "StellarVariable", "NonAccretorVariable", "StellarVariable"],
        "TDE": ["Transient", "NuclearTransient", "TDE", "TDE"],
        "SNIaNormal": ["Transient", "Supernova", "ThermonuclearIa", "SNIaNormal"],
        "SNIaPeculiar": ["Transient", "Supernova", "ThermonuclearIa", "SNIaPeculiar"],
        "SNIbFamily": ["Transient", "Supernova", "StrippedEnvelope", "SNIbFamily"],
        "SNIcFamily": ["Transient", "Supernova", "StrippedEnvelope", "SNIcFamily"],
        "SNIcBL": ["Transient", "Supernova", "StrippedEnvelope", "SNIcBL"],
        "SNIIb": ["Transient", "Supernova", "StrippedEnvelope", "SNIIb"],
        "SNIIPlateau": ["Transient", "Supernova", "HydrogenRichCC", "SNIIPlateau"],
        "SNIIn": ["Transient", "Supernova", "HydrogenRichCC", "SNIIn"],
        "SLSN": ["Transient", "Supernova", "Superluminous", "SLSN"],
        "UnresolvedSN": ["Transient", "Supernova", "UnresolvedSN", "UnresolvedSN"],
    },
)


ASTRO_MULTIMODAL_17C_TAXONOMY = _make_taxonomy(
    broad_classes=[
        "AGN",
        "QSOlike",
        "CVLike",
        "StellarVariable",
        "TDE",
        "SNIaNormal",
        "SNIaLuminous",
        "SNIaFast",
        "SNIaPeculiar",
        "SNIbFamily",
        "SNIcFamily",
        "SNIcBL",
        "SNIIb",
        "SNIIPlateau",
        "SNIIn",
        "SLSN",
        "UnresolvedSN",
    ],
    orig2broad={
        **{name: "AGN" for name in ["AGN"]},
        **{name: "QSOlike" for name in ["QSO", "Blazar", "BL Lac", "Seyfert", "Galactic Nuclei"]},
        **{name: "CVLike" for name in MM_ACCRETOR_SOURCES},
        **{name: "StellarVariable" for name in MM_STELLAR_VARIABLE_SOURCES},
        **{name: "TDE" for name in MM_TDE_SOURCES},
        **{name: "SNIaNormal" for name in MM_SNIA_NORMAL_SOURCES},
        **{name: "SNIaLuminous" for name in MM_SNIA_LUMINOUS_SOURCES},
        **{name: "SNIaFast" for name in MM_SNIA_FAST_SOURCES},
        **{name: "SNIaPeculiar" for name in MM_SNIA_PEC_SOURCES},
        **{name: "SNIbFamily" for name in MM_SNIB_SOURCES},
        **{name: "SNIcFamily" for name in MM_SNIC_SOURCES},
        **{name: "SNIcBL" for name in MM_SNICBL_SOURCES},
        **{name: "SNIIb" for name in MM_SNIIb_SOURCES},
        **{name: "SNIIPlateau" for name in MM_HRICH_SNII_SOURCES},
        **{name: "SNIIn" for name in MM_SNIIN_SOURCES},
        **{name: "SLSN" for name in MM_SLSN_SOURCES},
        **{name: "UnresolvedSN" for name in MM_UNRESOLVED_SN_SOURCES},
    },
    subclass_id2name=MM_17C_SOURCES,
    hierarchy_level_names=["domain", "family", "subfamily", "class"],
    broad2hierarchy_path={
        "AGN": ["Variable", "NuclearVariable", "AGNFamily", "AGN"],
        "QSOlike": ["Variable", "NuclearVariable", "AGNFamily", "QSOlike"],
        "CVLike": ["Variable", "StellarVariable", "AccretorVariable", "CVLike"],
        "StellarVariable": ["Variable", "StellarVariable", "NonAccretorVariable", "StellarVariable"],
        "TDE": ["Transient", "NuclearTransient", "TDE", "TDE"],
        "SNIaNormal": ["Transient", "Supernova", "ThermonuclearIa", "SNIaNormal"],
        "SNIaLuminous": ["Transient", "Supernova", "ThermonuclearIa", "SNIaLuminous"],
        "SNIaFast": ["Transient", "Supernova", "ThermonuclearIa", "SNIaFast"],
        "SNIaPeculiar": ["Transient", "Supernova", "ThermonuclearIa", "SNIaPeculiar"],
        "SNIbFamily": ["Transient", "Supernova", "StrippedEnvelope", "SNIbFamily"],
        "SNIcFamily": ["Transient", "Supernova", "StrippedEnvelope", "SNIcFamily"],
        "SNIcBL": ["Transient", "Supernova", "StrippedEnvelope", "SNIcBL"],
        "SNIIb": ["Transient", "Supernova", "StrippedEnvelope", "SNIIb"],
        "SNIIPlateau": ["Transient", "Supernova", "HydrogenRichCC", "SNIIPlateau"],
        "SNIIn": ["Transient", "Supernova", "HydrogenRichCC", "SNIIn"],
        "SLSN": ["Transient", "Supernova", "Superluminous", "SLSN"],
        "UnresolvedSN": ["Transient", "Supernova", "UnresolvedSN", "UnresolvedSN"],
    },
)


MM_PROD8_SOURCES = _ordered_unique(
    MM_NUCLEAR_AGN_SOURCES
    + MM_ACCRETOR_SOURCES
    + MM_STELLAR_VARIABLE_SOURCES
    + MM_TDE_SOURCES
    + MM_SNIA_ALL_SOURCES
    + MM_SESN_ALL_SOURCES
    + MM_HRICH_ALL_SOURCES
    + MM_SLSN_SOURCES
)


ASTRO_MULTIMODAL_PROD8C_TAXONOMY = _make_taxonomy(
    broad_classes=[
        "AGN-like",
        "Accreting WD Var",
        "Other Stellar Var",
        "TDE",
        "Ia-like SN",
        "Stripped Envelope SN",
        "H-rich CCSN",
        "Superluminous SN",
    ],
    orig2broad={
        **{name: "AGN-like" for name in MM_NUCLEAR_AGN_SOURCES},
        **{name: "Accreting WD Var" for name in MM_ACCRETOR_SOURCES},
        **{name: "Other Stellar Var" for name in MM_STELLAR_VARIABLE_SOURCES},
        **{name: "TDE" for name in MM_TDE_SOURCES},
        **{name: "Ia-like SN" for name in MM_SNIA_ALL_SOURCES},
        **{name: "Stripped Envelope SN" for name in MM_SESN_ALL_SOURCES},
        **{name: "H-rich CCSN" for name in MM_HRICH_ALL_SOURCES},
        **{name: "Superluminous SN" for name in MM_SLSN_SOURCES},
    },
    subclass_id2name=MM_PROD8_SOURCES,
    hierarchy_level_names=["domain", "family", "class"],
    broad2hierarchy_path={
        "AGN-like": ["Variable", "NuclearVariable", "AGN-like"],
        "Accreting WD Var": ["Variable", "StellarVariable", "Accreting WD Var"],
        "Other Stellar Var": ["Variable", "StellarVariable", "Other Stellar Var"],
        "TDE": ["Transient", "NuclearTransient", "TDE"],
        "Ia-like SN": ["Transient", "Supernova", "Ia-like SN"],
        "Stripped Envelope SN": ["Transient", "Supernova", "Stripped Envelope SN"],
        "H-rich CCSN": ["Transient", "Supernova", "H-rich CCSN"],
        "Superluminous SN": ["Transient", "Supernova", "Superluminous SN"],
    },
)


MM_PROD9_SOURCES = list(MM_PROD8_SOURCES)


ASTRO_MULTIMODAL_PROD9C_TAXONOMY = _make_taxonomy(
    broad_classes=[
        "NuclearAGN",
        "CVLike",
        "StellarVariable",
        "TDE",
        "SNIa",
        "SESN",
        "SNIIPlateau",
        "SNIIn",
        "SLSN",
    ],
    orig2broad={
        **{name: "NuclearAGN" for name in MM_NUCLEAR_AGN_SOURCES},
        **{name: "CVLike" for name in MM_ACCRETOR_SOURCES},
        **{name: "StellarVariable" for name in MM_STELLAR_VARIABLE_SOURCES},
        **{name: "TDE" for name in MM_TDE_SOURCES},
        **{name: "SNIa" for name in MM_SNIA_ALL_SOURCES},
        **{name: "SESN" for name in MM_SESN_ALL_SOURCES},
        **{name: "SNIIPlateau" for name in MM_HRICH_SNII_SOURCES},
        **{name: "SNIIn" for name in MM_SNIIN_SOURCES},
        **{name: "SLSN" for name in MM_SLSN_SOURCES},
    },
    subclass_id2name=MM_PROD9_SOURCES,
    hierarchy_level_names=["domain", "family", "subfamily", "class"],
    broad2hierarchy_path={
        "NuclearAGN": ["Variable", "NuclearVariable", "AGNFamily", "NuclearAGN"],
        "CVLike": ["Variable", "StellarVariable", "AccretorVariable", "CVLike"],
        "StellarVariable": ["Variable", "StellarVariable", "NonAccretorVariable", "StellarVariable"],
        "TDE": ["Transient", "NuclearTransient", "TDE", "TDE"],
        "SNIa": ["Transient", "Supernova", "ThermonuclearIa", "SNIa"],
        "SESN": ["Transient", "Supernova", "StrippedEnvelope", "SESN"],
        "SNIIPlateau": ["Transient", "Supernova", "HydrogenRichCC", "SNIIPlateau"],
        "SNIIn": ["Transient", "Supernova", "HydrogenRichCC", "SNIIn"],
        "SLSN": ["Transient", "Supernova", "Superluminous", "SLSN"],
    },
)


MM_PROD10_SOURCES = list(MM_PROD8_SOURCES)


ASTRO_MULTIMODAL_PROD10C_TAXONOMY = _make_taxonomy(
    broad_classes=[
        "NuclearAGN",
        "CVLike",
        "StellarVariable",
        "TDE",
        "SNIa",
        "SESN",
        "SNIIb",
        "SNIIPlateau",
        "SNIIn",
        "SLSN",
    ],
    orig2broad={
        **{name: "NuclearAGN" for name in MM_NUCLEAR_AGN_SOURCES},
        **{name: "CVLike" for name in MM_ACCRETOR_SOURCES},
        **{name: "StellarVariable" for name in MM_STELLAR_VARIABLE_SOURCES},
        **{name: "TDE" for name in MM_TDE_SOURCES},
        **{name: "SNIa" for name in MM_SNIA_ALL_SOURCES},
        **{name: "SESN" for name in MM_SESN_CORE_SOURCES},
        **{name: "SNIIb" for name in MM_SNIIb_SOURCES},
        **{name: "SNIIPlateau" for name in MM_HRICH_SNII_SOURCES},
        **{name: "SNIIn" for name in MM_SNIIN_SOURCES},
        **{name: "SLSN" for name in MM_SLSN_SOURCES},
    },
    subclass_id2name=MM_PROD10_SOURCES,
    hierarchy_level_names=["domain", "family", "subfamily", "class"],
    broad2hierarchy_path={
        "NuclearAGN": ["Variable", "NuclearVariable", "AGNFamily", "NuclearAGN"],
        "CVLike": ["Variable", "StellarVariable", "AccretorVariable", "CVLike"],
        "StellarVariable": ["Variable", "StellarVariable", "NonAccretorVariable", "StellarVariable"],
        "TDE": ["Transient", "NuclearTransient", "TDE", "TDE"],
        "SNIa": ["Transient", "Supernova", "ThermonuclearIa", "SNIa"],
        "SESN": ["Transient", "Supernova", "StrippedEnvelope", "SESN"],
        "SNIIb": ["Transient", "Supernova", "StrippedEnvelope", "SNIIb"],
        "SNIIPlateau": ["Transient", "Supernova", "HydrogenRichCC", "SNIIPlateau"],
        "SNIIn": ["Transient", "Supernova", "HydrogenRichCC", "SNIIn"],
        "SLSN": ["Transient", "Supernova", "Superluminous", "SLSN"],
    },
)


MM_EARLY7_SOURCES = list(MM_PROD8_SOURCES)


ASTRO_MULTIMODAL_EARLY7C_TAXONOMY = _make_taxonomy(
    broad_classes=[
        "NuclearAGN",
        "CVLike",
        "StellarVariable",
        "TDE",
        "SNIa",
        "CoreCollapse",
        "SLSN",
    ],
    orig2broad={
        **{name: "NuclearAGN" for name in MM_NUCLEAR_AGN_SOURCES},
        **{name: "CVLike" for name in MM_ACCRETOR_SOURCES},
        **{name: "StellarVariable" for name in MM_STELLAR_VARIABLE_SOURCES},
        **{name: "TDE" for name in MM_TDE_SOURCES},
        **{name: "SNIa" for name in MM_SNIA_ALL_SOURCES},
        **{name: "CoreCollapse" for name in _ordered_unique(MM_SESN_ALL_SOURCES + MM_HRICH_ALL_SOURCES)},
        **{name: "SLSN" for name in MM_SLSN_SOURCES},
    },
    subclass_id2name=MM_EARLY7_SOURCES,
    hierarchy_level_names=["domain", "family", "subfamily", "class"],
    broad2hierarchy_path={
        "NuclearAGN": ["Variable", "NuclearVariable", "AGNFamily", "NuclearAGN"],
        "CVLike": ["Variable", "StellarVariable", "AccretorVariable", "CVLike"],
        "StellarVariable": ["Variable", "StellarVariable", "NonAccretorVariable", "StellarVariable"],
        "TDE": ["Transient", "NuclearTransient", "TDE", "TDE"],
        "SNIa": ["Transient", "Supernova", "ThermonuclearIa", "SNIa"],
        "CoreCollapse": ["Transient", "Supernova", "CoreCollapse", "CoreCollapse"],
        "SLSN": ["Transient", "Supernova", "Superluminous", "SLSN"],
    },
)


MM_EARLY8_SOURCES = list(MM_PROD8_SOURCES)


ASTRO_MULTIMODAL_EARLY8C_TAXONOMY = _make_taxonomy(
    broad_classes=[
        "NuclearAGN",
        "CVLike",
        "StellarVariable",
        "TDE",
        "SNIa",
        "SESN",
        "HydrogenRichCC",
        "SLSN",
    ],
    orig2broad={
        **{name: "NuclearAGN" for name in MM_NUCLEAR_AGN_SOURCES},
        **{name: "CVLike" for name in MM_ACCRETOR_SOURCES},
        **{name: "StellarVariable" for name in MM_STELLAR_VARIABLE_SOURCES},
        **{name: "TDE" for name in MM_TDE_SOURCES},
        **{name: "SNIa" for name in MM_SNIA_ALL_SOURCES},
        **{name: "SESN" for name in MM_SESN_ALL_SOURCES},
        **{name: "HydrogenRichCC" for name in MM_HRICH_ALL_SOURCES},
        **{name: "SLSN" for name in MM_SLSN_SOURCES},
    },
    subclass_id2name=MM_EARLY8_SOURCES,
    hierarchy_level_names=["domain", "family", "subfamily", "class"],
    broad2hierarchy_path={
        "NuclearAGN": ["Variable", "NuclearVariable", "AGNFamily", "NuclearAGN"],
        "CVLike": ["Variable", "StellarVariable", "AccretorVariable", "CVLike"],
        "StellarVariable": ["Variable", "StellarVariable", "NonAccretorVariable", "StellarVariable"],
        "TDE": ["Transient", "NuclearTransient", "TDE", "TDE"],
        "SNIa": ["Transient", "Supernova", "ThermonuclearIa", "SNIa"],
        "SESN": ["Transient", "Supernova", "StrippedEnvelope", "SESN"],
        "HydrogenRichCC": ["Transient", "Supernova", "HydrogenRichCC", "HydrogenRichCC"],
        "SLSN": ["Transient", "Supernova", "Superluminous", "SLSN"],
    },
)


TAXONOMY_PRESETS: Dict[str, Taxonomy] = {
    "default": DEFAULT_TAXONOMY,
    "scheme_a_5c": SCHEME_A_5C_TAXONOMY,
    "sn_photoid_5c": PHOTOID_SN5_TAXONOMY,
    "sn_photoid_6c": PHOTOID_SN6_TAXONOMY,
    "transient_variable_5c": TRANSIENT_VARIABLE_5C_TAXONOMY,
    "transient_variable_4c": TRANSIENT_VARIABLE_4C_TAXONOMY,
    "astro_multimodal_15c": ASTRO_MULTIMODAL_15C_TAXONOMY,
    "astro_multimodal_17c": ASTRO_MULTIMODAL_17C_TAXONOMY,
    "astro_multimodal_prod8c": ASTRO_MULTIMODAL_PROD8C_TAXONOMY,
    "astro_multimodal_prod9c": ASTRO_MULTIMODAL_PROD9C_TAXONOMY,
    "astro_multimodal_prod10c": ASTRO_MULTIMODAL_PROD10C_TAXONOMY,
    "astro_multimodal_early7c": ASTRO_MULTIMODAL_EARLY7C_TAXONOMY,
    "astro_multimodal_early8c": ASTRO_MULTIMODAL_EARLY8C_TAXONOMY,
}


TAXONOMY_ALIASES: Dict[str, str] = {
    "orig": "default",
    "legacy": "default",
    "schemea": "scheme_a_5c",
    "scheme_a": "scheme_a_5c",
    "optiona": "scheme_a_5c",
    "a5": "scheme_a_5c",
    "sn5": "sn_photoid_5c",
    "photoid5": "sn_photoid_5c",
    "photoid_5": "sn_photoid_5c",
    "sn6": "sn_photoid_6c",
    "photoid6": "sn_photoid_6c",
    "photoid_6": "sn_photoid_6c",
    "early7": "astro_multimodal_early7c",
    "early8": "astro_multimodal_early8c",
    "tv5": "transient_variable_5c",
    "transient_variable5": "transient_variable_5c",
    "transientvariable5": "transient_variable_5c",
    "tv4": "transient_variable_4c",
    "transient_variable4": "transient_variable_4c",
    "transientvariable4": "transient_variable_4c",
    "astro15": "astro_multimodal_15c",
    "multimodal15": "astro_multimodal_15c",
    "astro17": "astro_multimodal_17c",
    "multimodal17": "astro_multimodal_17c",
    "astroprod8": "astro_multimodal_prod8c",
    "multimodalprod8": "astro_multimodal_prod8c",
    "astroprod9": "astro_multimodal_prod9c",
    "multimodalprod9": "astro_multimodal_prod9c",
    "astroprod10": "astro_multimodal_prod10c",
    "multimodalprod10": "astro_multimodal_prod10c",
}


def list_taxonomy_presets() -> List[str]:
    return sorted(TAXONOMY_PRESETS.keys())


def get_taxonomy(preset: Optional[str]) -> Taxonomy:
    if preset is None:
        return DEFAULT_TAXONOMY
    key = str(preset).strip().lower()
    key = TAXONOMY_ALIASES.get(key, key)
    if key not in TAXONOMY_PRESETS:
        raise ValueError(
            f"Unknown taxonomy preset `{preset}`. "
            f"Available: {sorted(TAXONOMY_PRESETS.keys())}"
        )
    return TAXONOMY_PRESETS[key]
