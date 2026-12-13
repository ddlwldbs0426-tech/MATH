
import copy
import io
import re
import math

import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from Bio.PDB import PDBParser, MMCIFParser, ShrakeRupley
from Bio.PDB.Polypeptide import is_aa


# ============================================================
# 1. 기본 설정
# ============================================================

st.set_page_config(
    page_title="Protein 3D Math Analyzer",
    page_icon="🧬",
    layout="wide"
)

UNIPROT_SEARCH = (
    "https://rest.uniprot.org/uniprotkb/search"
)

UNIPROT_ENTRY = (
    "https://rest.uniprot.org/uniprotkb"
)

ALPHAFOLD_API = (
    "https://alphafold.ebi.ac.uk/api/prediction"
)

ORGANISMS = {
    "사람 (Homo sapiens)": "9606",
    "생쥐 (Mus musculus)": "10090",
    "랫트 (Rattus norvegicus)": "10116",
    "소 (Bos taurus)": "9913",
    "대장균 (Escherichia coli)": "562",
    "전체 생물종": None
}

VDW_RADII = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "F": 1.47,
    "CL": 1.75,
    "SE": 1.90
}

AA_MAP = {
    "ALA": "A", "ARG": "R", "ASN": "N",
    "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H",
    "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M"
}

KERATIN_ACCESSIONS = {
    "Q15323": ("KRT31", "모발 제1형 케라틴"),
    "O43790": ("KRT86", "모발 제2형 케라틴"),
    "P04264": ("KRT1", "상피 케라틴"),
    "P02533": ("KRT14", "상피 케라틴"),
    "P13647": ("KRT5", "상피 케라틴")
}

DIRECT_IDS = {
    "KRT31": "Q15323",
    "KRT86": "O43790",
    "KRT1": "P04264",
    "KRT14": "P02533",
    "KRT5": "P13647",
    "TNF": "P01375",
    "TNFALPHA": "P01375"
}


# ============================================================
# 2. 과학적 분위기의 앱 디자인
# ============================================================

st.markdown("""
<style>

/* 전체 배경 */
.stApp {
    background:
        radial-gradient(
            ellipse at 10% 5%,
            rgba(36, 123, 170, 0.26),
            transparent 36%
        ),
        radial-gradient(
            ellipse at 90% 15%,
            rgba(137, 73, 190, 0.23),
            transparent 32%
        ),
        radial-gradient(
            ellipse at 55% 90%,
            rgba(14, 148, 150, 0.14),
            transparent 40%
        ),
        linear-gradient(
            135deg,
            #07101f 0%,
            #101a32 45%,
            #11122c 100%
        );
    color: #eef5ff;
}

/* 별빛 효과 */
.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    opacity: 0.24;
    background-image:
        radial-gradient(1px 1px at 10% 20%, white 99%, transparent),
        radial-gradient(2px 2px at 35% 70%, #9edfff 99%, transparent),
        radial-gradient(1px 1px at 75% 25%, white 99%, transparent),
        radial-gradient(2px 2px at 91% 65%, #d5b5ff 99%, transparent),
        radial-gradient(1px 1px at 50% 45%, white 99%, transparent);
    background-size: 240px 240px;
}

/* 앱 본문 */
[data-testid="stAppViewContainer"] {
    background: transparent;
}

[data-testid="stHeader"] {
    background: rgba(5, 12, 27, 0.55);
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 4rem;
    position: relative;
    z-index: 1;
}

/* 사이드바 */
[data-testid="stSidebar"] {
    background:
        linear-gradient(
            180deg,
            rgba(13, 29, 55, 0.98),
            rgba(18, 20, 48, 0.98)
        );
    border-right: 1px solid rgba(115, 178, 227, 0.2);
}

[data-testid="stSidebar"] * {
    color: #e7f2ff;
}

/* 기본 글씨 */
h1, h2, h3, h4, p, label {
    color: #edf5ff !important;
}

[data-testid="stCaptionContainer"] {
    color: #aabbd5 !important;
}

/* 메인 히어로 */
.hero {
    padding: 34px 36px;
    border: 1px solid rgba(145, 205, 255, 0.27);
    border-radius: 22px;
    background:
        radial-gradient(
            ellipse at 85% 20%,
            rgba(119, 83, 206, 0.24),
            transparent 45%
        ),
        linear-gradient(
            120deg,
            rgba(14, 43, 74, 0.91),
            rgba(35, 26, 71, 0.87)
        );
    box-shadow:
        0 15px 55px rgba(0, 0, 0, 0.25),
        inset 0 1px rgba(255, 255, 255, 0.08);
    margin-bottom: 25px;
}

.hero-tag {
    color: #86dcf5;
    font-size: 0.78rem;
    font-weight: 800;
    letter-spacing: 3px;
}

.hero h1 {
    font-size: 2.3rem;
    font-weight: 850;
    margin: 12px 0;
    color: #ffffff !important;
}

.hero p {
    color: #c6d7ef !important;
    line-height: 1.7;
    margin-bottom: 0;
}

.hero-glow {
    color: #83e5ff;
}

/* 단계 카드 */
.step-card {
    padding: 18px;
    min-height: 125px;
    background: rgba(23, 43, 72, 0.77);
    border: 1px solid rgba(137, 191, 230, 0.22);
    border-radius: 15px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.13);
}

.step-number {
    color: #84dfff;
    font-size: 0.76rem;
    font-weight: 800;
    letter-spacing: 2px;
}

.step-title {
    color: #ffffff;
    font-size: 1rem;
    font-weight: 800;
    margin-top: 9px;
}

.step-desc {
    color: #b3c5de;
    font-size: 0.79rem;
    margin-top: 6px;
}

/* 섹션 구분 */
.section-heading {
    display: flex;
    align-items: center;
    gap: 13px;
    margin: 24px 0 16px 0;
    padding: 13px 16px;
    border-left: 4px solid #5cd6e9;
    border-radius: 4px 13px 13px 4px;
    background: linear-gradient(
        90deg,
        rgba(42, 124, 160, 0.22),
        rgba(42, 124, 160, 0.02)
    );
}

.section-number {
    color: #7de8fa;
    font-size: 1.25rem;
    font-weight: 850;
}

.section-title {
    color: #f5f9ff;
    font-size: 1.12rem;
    font-weight: 800;
}

.section-desc {
    color: #aebfd6;
    font-size: 0.78rem;
    margin-top: 3px;
}

/* 탭 */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(12, 25, 48, 0.75);
    padding: 8px;
    border: 1px solid rgba(130, 183, 223, 0.2);
    border-radius: 14px;
}

.stTabs [data-baseweb="tab"] {
    background: rgba(48, 65, 98, 0.48);
    border-radius: 10px;
    color: #d6e6fa;
    padding: 11px 15px;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(
        120deg,
        #247c9b,
        #6550a3
    ) !important;
    color: white !important;
}

/* 입력창 */
.stTextInput input,
.stTextArea textarea {
    background: rgba(20, 37, 65, 0.88) !important;
    color: #f3f8ff !important;
    border: 1px solid rgba(142, 193, 229, 0.36) !important;
    border-radius: 10px !important;
}

.stSelectbox [data-baseweb="select"] {
    background: rgba(20, 37, 65, 0.88) !important;
    color: #f3f8ff !important;
}

.stSelectbox [data-baseweb="select"] * {
    color: #f3f8ff !important;
}

/* 버튼 */
.stButton button,
.stFormSubmitButton button,
.stDownloadButton button {
    color: #ffffff !important;
    background: linear-gradient(
        110deg,
        #277eaa,
        #6654a7
    ) !important;
    border: 1px solid rgba(166, 213, 255, 0.3) !important;
    border-radius: 10px !important;
    min-height: 42px;
    font-weight: 700;
    transition: 0.2s;
}

.stButton button:hover,
.stFormSubmitButton button:hover,
.stDownloadButton button:hover {
    border-color: #9aeaff !important;
    box-shadow: 0 0 18px rgba(77, 204, 236, 0.3);
}

/* 지표 카드 */
[data-testid="stMetric"] {
    background: linear-gradient(
        140deg,
        rgba(29, 56, 89, 0.84),
        rgba(34, 37, 76, 0.84)
    );
    border: 1px solid rgba(145, 200, 241, 0.23);
    border-radius: 15px;
    padding: 17px 18px;
}

[data-testid="stMetricLabel"] {
    color: #b9cce6 !important;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
}

/* 데이터프레임 */
[data-testid="stDataFrame"] {
    border: 1px solid rgba(145, 200, 241, 0.25);
    border-radius: 12px;
    overflow: hidden;
}

/* 알림창 */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* 구분선 */
hr {
    border-color: rgba(145, 200, 241, 0.2);
}

/* 코드와 수식 */
.stCodeBlock {
    border: 1px solid rgba(145, 200, 241, 0.2);
    border-radius: 12px;
}

/* Expander */
[data-testid="stExpander"] {
    background: rgba(19, 36, 62, 0.68);
    border: 1px solid rgba(145, 200, 241, 0.22);
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. 화면 구성용 함수
# ============================================================

def section_heading(number, title, description=""):

    st.markdown(
        f"""
        <div class="section-heading">
            <div class="section-number">{number}</div>
            <div>
                <div class="section-title">{title}</div>
                <div class="section-desc">{description}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def step_card(number, title, description):

    st.markdown(
        f"""
        <div class="step-card">
            <div class="step-number">{number}</div>
            <div class="step-title">{title}</div>
            <div class="step-desc">{description}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 4. UniProt 데이터 처리
# ============================================================

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_uniprot_entry(accession):

    response = requests.get(

        f"{UNIPROT_ENTRY}/{accession}.json",

        headers={
            "Accept": "application/json"
        },

        timeout=30

    )

    response.raise_for_status()

    entry = response.json()

    description = entry.get(
        "proteinDescription", {}
    )

    name = (
        description.get("recommendedName", {})
        .get("fullName", {})
        .get("value")
    )

    if not name:

        alternatives = description.get(
            "alternativeNames", []
        )

        if alternatives:

            name = (
                alternatives[0]
                .get("fullName", {})
                .get("value")
            )

    genes = [

        g.get("geneName", {}).get("value", "")

        for g in entry.get("genes", [])

    ]

    genes = [
        g for g in genes if g
    ]

    organism = entry.get(
        "organism", {}
    )

    sequence = entry.get(
        "sequence", {}
    )

    function = "기능 설명을 찾지 못했습니다."

    for comment in entry.get("comments", []):

        if comment.get("commentType") == "FUNCTION":

            texts = comment.get("texts", [])

            if texts:

                function = texts[0].get(
                    "value",
                    function
                )

                break

    return {

        "accession": accession,

        "name": (
            name
            or entry.get("uniProtkbId", accession)
        ),

        "gene": (
            ", ".join(genes)
            if genes else "정보 없음"
        ),

        "organism": organism.get(
            "scientificName",
            "정보 없음"
        ),

        "organism_id": organism.get(
            "taxonId"
        ),

        "length": sequence.get(
            "length", 0
        ),

        "sequence": sequence.get(
            "value", ""
        ),

        "function": function,

    }


# ============================================================
# 5. 단백질 검색
# ============================================================

def normalize_text(text):

    text = str(text).strip().lower()

    text = text.replace("α", "alpha")

    return re.sub(
        r"[\s_\-]+",
        "",
        text
    )


@st.cache_data(ttl=3600, show_spinner=False)
def search_uniprot_api(term, organism_id):

    headers = {
        "Accept": "application/json",
        "User-Agent": "Protein3DMathAnalyzer/1.0"
    }

    queries = [

        f'protein_name:"{term}"',

        f"gene:{term}",

    ]

    results = {}

    for query_part in queries:

        query = f"({query_part})"

        if organism_id:

            query += (
                f" AND organism_id:{organism_id}"
            )

        params = {

            "query": query,

            "format": "json",

            "size": 25,

            "fields": (
                "accession,id,protein_name,"
                "gene_names,organism_name,length"
            )

        }

        try:

            response = requests.get(

                UNIPROT_SEARCH,

                params=params,

                headers=headers,

                timeout=30

            )

            response.raise_for_status()

            for entry in response.json().get(
                "results", []
            ):

                accession = entry.get(
                    "primaryAccession"
                )

                if accession:

                    results[accession] = (
                        fetch_uniprot_entry(accession)
                    )

            if results:
                break

        except (
            requests.RequestException,
            ValueError
        ):

            continue

    return list(results.values())


def search_protein(term, organism_id):

    key = normalize_text(term)

    # 한국어 이름을 인식
    aliases = {

        "인슐린": "insulin",

        "헤모글로빈": "hemoglobin",

        "콜라겐": "collagen",

        "액틴": "actin",

        "미오신": "myosin",

        "튜불린": "tubulin",

        "종양괴사인자": "TNF",

        "종양괴사인자알파": "TNF",

        "티엔에프알파": "TNF",

    }

    term = aliases.get(
        key,
        term
    )

    key = normalize_text(term)

    # 모발 케라틴 / 일반 케라틴 검색
    hair_search = (

        "케라틴" in term

        and (
            "모발" in term
            or "머리카락" in term
        )

    ) or (

        "keratin" in key

        and "hair" in key

    )

    generic_keratin = (
        key in {
            "케라틴",
            "keratin",
            "keratins"
        }
    )

    # 직접 연결할 수 있는 단백질
    direct_ids = {

        "krt31": "Q15323",
        "q15323": "Q15323",

        "krt86": "O43790",
        "o43790": "O43790",

        "krt1": "P04264",
        "p04264": "P04264",

        "krt14": "P02533",
        "p02533": "P02533",

        "krt5": "P13647",
        "p13647": "P13647",

        "tnf": "P01375",
        "tnfalpha": "P01375",
        "p01375": "P01375"

    }

    if key in direct_ids:

        accession = direct_ids[key]

        return [
            fetch_uniprot_entry(accession)
        ]

    if hair_search or generic_keratin:

        if organism_id not in (None, "9606"):

            return search_uniprot_api(
                "keratin",
                organism_id
            )

        if hair_search:

            selected = [
                "Q15323",
                "O43790"
            ]

        else:

            selected = [
                "Q15323",
                "O43790",
                "P04264",
                "P02533",
                "P13647"
            ]

        results = []

        for accession in selected:

            try:

                results.append(
                    fetch_uniprot_entry(
                        accession
                    )
                )

            except requests.RequestException:

                continue

        return results

    if re.fullmatch(
        r"[A-Z0-9]{6,10}",
        term.upper()
    ):

        try:

            item = fetch_uniprot_entry(
                term.upper()
            )

            if (
                organism_id is None
                or item["organism_id"] == int(organism_id)
            ):

                return [item]

            return []

        except requests.RequestException:

            return []

    return search_uniprot_api(
        term,
        organism_id
    )


# ============================================================
# 6. AlphaFold API
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def get_alphafold_models(accession):

    response = requests.get(

        f"{ALPHAFOLD_API}/{accession}",

        headers={
            "Accept": "application/json"
        },

        timeout=30

    )

    if response.status_code == 404:

        return []

    response.raise_for_status()

    payload = response.json()

    if isinstance(payload, dict):

        payload = [payload]

    models = []

    for item in payload:

        models.append({

            "model_id": (
                item.get("modelEntityId")
                or item.get("entryId")
                or "Unknown"
            ),

            "sequence": (
                item.get("sequence")
                or item.get("uniprotSequence")
                or ""
            ),

            "start": (
                item.get("sequenceStart")
                or item.get("uniprotStart")
                or 1
            ),

            "end": (
                item.get("sequenceEnd")
                or item.get("uniprotEnd")
                or 0
            ),

            "version": item.get(
                "latestVersion"
            ),

            "global_metric": item.get(
                "globalMetricValue"
            ),

            "pdb_url": item.get(
                "pdbUrl"
            ),

            "cif_url": item.get(
                "cifUrl"
            ),

        })

    models.sort(
        key=lambda x: x.get("version") or 0,
        reverse=True
    )

    return models


# ============================================================
# 7. 구조 파일 다운로드
# ============================================================

@st.cache_data(ttl=86400, show_spinner=False)
def download_structure(
    pdb_url,
    cif_url
):

    options = [

        (cif_url, "cif"),

        (pdb_url, "pdb")

    ]

    errors = []

    for url, fmt in options:

        if not url:
            continue

        try:

            response = requests.get(
                url,
                timeout=60
            )

            response.raise_for_status()

            if response.text.strip():

                return (
                    response.text,
                    fmt,
                    url
                )

        except requests.RequestException as exc:

            errors.append(str(exc))

    raise RuntimeError(
        "구조 파일 다운로드 실패: "
        + " / ".join(errors)
    )


# ============================================================
# 8. PDB / mmCIF 구조 읽기
# ============================================================

def parse_model(text, fmt):

    if fmt == "cif":

        parser = MMCIFParser(
            QUIET=True
        )

    else:

        parser = PDBParser(
            QUIET=True
        )

    structure = parser.get_structure(
        "protein",
        io.StringIO(text)
    )

    models = list(
        structure.get_models()
    )

    if not models:

        raise ValueError(
            "구조 파일에서 모델을 찾지 못했습니다."
        )

    return models[0]


# ============================================================
# 9. 원자 좌표와 반지름 추출
# ============================================================

def extract_atom_data(model):

    coordinates = []
    radii = []

    for chain in model:

        for residue in chain:

            if not is_aa(
                residue,
                standard=False
            ):
                continue

            for atom in residue:

                element = (
                    atom.element or ""
                ).strip().upper()

                if element in {"H", "D"}:
                    continue

                if not element:

                    element = atom.name[0].upper()

                coordinates.append(
                    np.asarray(
                        atom.coord,
                        dtype=float
                    )
                )

                radii.append(
                    VDW_RADII.get(
                        element,
                        1.70
                    )
                )

    if not coordinates:

        raise ValueError(
            "분석할 원자 좌표가 없습니다."
        )

    return (
        np.asarray(coordinates),
        np.asarray(radii)
    )


# ============================================================
# 10. 잔기 및 Cα 좌표 추출
# ============================================================

def extract_residues(model):

    rows = []

    ca_coords = []
    labels = []
    confidence = []

    index = 0

    for chain in model:

        for residue in chain:

            if not is_aa(
                residue,
                standard=False
            ):
                continue

            if "CA" not in residue:
                continue

            index += 1

            ca = residue["CA"]

            aa = AA_MAP.get(
                residue.resname.upper(),
                "X"
            )

            number = residue.id[1]

            label = (
                f"{chain.id}:{aa}{number}"
            )

            plddt = float(
                ca.bfactor
            )

            ca_coords.append(
                np.asarray(
                    ca.coord,
                    dtype=float
                )
            )

            labels.append(label)

            confidence.append(plddt)

            rows.append({

                "순번": index,

                "체인": chain.id,

                "잔기": label,

                "아미노산": aa,

                "잔기 번호": number,

                "pLDDT": plddt

            })

    if not rows:

        raise ValueError(
            "Cα 원자를 찾지 못했습니다."
        )

    return (

        pd.DataFrame(rows),

        np.asarray(ca_coords),

        labels,

        np.asarray(confidence)

    )


# ============================================================
# 11. 절단 방향 설정
# ============================================================

def transform_coordinates(
    coords,
    direction
):

    center = coords.mean(axis=0)

    centered = coords - center

    if direction == "PCA 주축":

        _, _, vt = np.linalg.svd(
            centered,
            full_matrices=False
        )

        basis = vt

        axis_index = 0

        axis_name = "PCA 주축"

    else:

        basis = np.eye(3)

        axis_index = {
            "X축": 0,
            "Y축": 1,
            "Z축": 2
        }[direction]

        axis_name = direction

    transformed = (
        centered @ basis.T
    )

    return (
        transformed,
        axis_index,
        axis_name
    )


# ============================================================
# 12. 실제 구조를 voxel로 분할
# ============================================================

def calculate_voxel_sections(
    atom_coords,
    atom_radii,
    voxel_size,
    direction,
    max_voxels=500000
):

    transformed, axis_index, axis_name = (
        transform_coordinates(
            atom_coords,
            direction
        )
    )

    spacing = float(voxel_size)

    max_radius = float(
        np.max(atom_radii)
    )

    mins = (
        transformed.min(axis=0)
        - max_radius
        - spacing
    )

    maxs = (
        transformed.max(axis=0)
        + max_radius
        + spacing
    )

    shape = np.ceil(
        (maxs - mins) / spacing
    ).astype(int)

    shape = np.maximum(shape, 1)

    # 메모리 사용량 제한
    while int(np.prod(shape)) > max_voxels:

        spacing *= 1.15

        mins = (
            transformed.min(axis=0)
            - max_radius
            - spacing
        )

        maxs = (
            transformed.max(axis=0)
            + max_radius
            + spacing
        )

        shape = np.ceil(
            (maxs - mins) / spacing
        ).astype(int)

        shape = np.maximum(shape, 1)

    axes = [

        mins[i]
        + (
            np.arange(shape[i]) + 0.5
        ) * spacing

        for i in range(3)

    ]

    occupied = np.zeros(
        tuple(shape),
        dtype=bool
    )

    # 각 원자를 반데르발스 구로 표현
    for coord, radius in zip(
        transformed,
        atom_radii
    ):

        low = np.floor(
            (coord - radius - mins) / spacing
        ).astype(int)

        high = np.floor(
            (coord + radius - mins) / spacing
        ).astype(int)

        low = np.maximum(
            low,
            0
        )

        high = np.minimum(
            high,
            shape - 1
        )

        if np.any(high < low):
            continue

        xs = axes[0][
            low[0]:high[0] + 1
        ]

        ys = axes[1][
            low[1]:high[1] + 1
        ]

        zs = axes[2][
            low[2]:high[2] + 1
        ]

        dx2 = (
            xs[:, None, None] - coord[0]
        ) ** 2

        dy2 = (
            ys[None, :, None] - coord[1]
        ) ** 2

        dz2 = (
            zs[None, None, :] - coord[2]
        ) ** 2

        inside = (
            dx2 + dy2 + dz2
        ) <= radius ** 2

        sx = slice(
            low[0],
            high[0] + 1
        )

        sy = slice(
            low[1],
            high[1] + 1
        )

        sz = slice(
            low[2],
            high[2] + 1
        )

        occupied[
            sx, sy, sz
        ] |= inside

    # 단면을 구성하는 두 좌표축
    plane_axes = [
        i for i in range(3)
        if i != axis_index
    ]

    # 원래 모든 단면의 넓이
    area_all = (
        occupied.sum(
            axis=tuple(plane_axes)
        ) * spacing ** 2
    ).astype(float)

    axis_positions = axes[axis_index]

    # 단백질이 실제로 차지하는 단면의 원래 배열 인덱스
    slice_indices = np.flatnonzero(
        area_all > 0
    )

    if len(slice_indices) < 2:

        raise ValueError(
            "단면 데이터가 부족합니다. "
            "다른 절단 방향이나 격자 간격을 선택해 주세요."
        )

    # 중요: 단면 배열과 원래 격자 인덱스를 함께 저장
    # 이 방식으로 이전의 area_all KeyError 문제를 방지
    areas = area_all[slice_indices]

    x_values = axis_positions[
        slice_indices
    ]

    # 정적분의 리만 합 근사
    volume = float(
        np.sum(areas) * spacing
    )

    # voxel 개수로 계산한 부피
    voxel_volume = float(
        occupied.sum() * spacing ** 3
    )

    # 미분: 중앙 차분 및 가장자리 차분
    derivative = np.gradient(
        areas,
        x_values,
        edge_order=2 if len(areas) >= 3 else 1
    )

    # 단면 넓이의 극대 및 극소 후보
    maxima = []
    minima = []

    for i in range(1, len(areas) - 1):

        if (
            areas[i] > areas[i - 1]
            and areas[i] >= areas[i + 1]
        ):

            maxima.append(i)

        elif (
            areas[i] < areas[i - 1]
            and areas[i] <= areas[i + 1]
        ):

            minima.append(i)

    return {

        "occupied": occupied,

        "axes": axes,

        "area_all": area_all,

        "slice_indices": slice_indices,

        "area": areas,

        "x": x_values,

        "derivative": derivative,

        "volume": volume,

        "voxel_volume": voxel_volume,

        "spacing": spacing,

        "voxel_count": int(
            occupied.sum()
        ),

        "axis_index": axis_index,

        "axis_name": axis_name,

        "plane_axes": plane_axes,

        "shape": tuple(
            int(v) for v in shape
        ),

    }


# ============================================================
# 13. SASA 계산
# ============================================================

def calculate_sasa(model):

    protein = copy.deepcopy(model)

    for chain in list(protein):

        for residue in list(chain):

            if not is_aa(
                residue,
                standard=False
            ):

                chain.detach_child(
                    residue.id
                )

                continue

            for atom in list(residue):

                if (
                    atom.element or ""
                ).strip().upper() in {"H", "D"}:

                    residue.detach_child(
                        atom.id
                    )

    ShrakeRupley(
        n_points=100
    ).compute(
        protein,
        level="R"
    )

    rows = []

    for chain in protein:

        for residue in chain:

            if not is_aa(
                residue,
                standard=False
            ):
                continue

            rows.append({

                "체인": chain.id,

                "잔기 번호": residue.id[1],

                "아미노산": residue.resname,

                "SASA (Å²)": float(
                    getattr(residue, "sasa", 0.0)
                )

            })

    df = pd.DataFrame(rows)

    total = (
        float(df["SASA (Å²)"].sum())
        if not df.empty else 0.0
    )

    return total, df


# ============================================================
# 14. 단백질 기능 및 활용 해석
# ============================================================

def biological_interpretation(protein):

    accession = protein["accession"]

    if accession == "Q15323":

        return {

            "title": "KRT31 · 제1형 모발 케라틴",

            "function": (
                "모발의 피질에 존재하는 제1형 케라틴으로, "
                "제2형 케라틴과 함께 케라틴 중간섬유를 구성합니다."
            ),

            "application": (
                "KRT31 단백질 사슬의 입체적 형태와 부피를 "
                "정량화할 수 있습니다. KRT86과 비교하면 "
                "제1형과 제2형 케라틴의 구조적 특징을 "
                "탐색하는 기초 자료로 활용할 수 있습니다."
            ),

            "limitation": (
                "단일 KRT31 구조만으로 실제 모발 섬유의 "
                "강도나 탄성을 판단할 수 없습니다."
            )

        }

    if accession == "O43790":

        return {

            "title": "KRT86 · 제2형 모발 케라틴",

            "function": (
                "모발을 구성하는 제2형 케라틴으로, "
                "제1형 케라틴과 함께 중간섬유의 형성에 관여합니다."
            ),

            "application": (
                "KRT86의 입체적 형태와 부피를 정량화하고, "
                "KRT31과 비교하여 모발 케라틴의 구조적 차이를 "
                "분석하는 기초 자료로 활용할 수 있습니다."
            ),

            "limitation": (
                "단일 KRT86 구조만으로 실제 모발의 물리적 "
                "특성을 직접 계산할 수는 없습니다."
            )

        }

    if accession == "P01375":

        return {

            "title": "TNF-α · 종양괴사인자",

            "function": (
                "면역과 염증 반응에 관여하는 사이토카인입니다."
            ),

            "application": (
                "항체 바이오의약품이 표적으로 삼는 단백질의 "
                "입체적 형태와 표면적을 이해하는 기초 자료로 "
                "활용할 수 있습니다."
            ),

            "limitation": (
                "일반적인 AlphaFold 단량체 구조는 생리적인 "
                "TNF-α 삼량체나 항체와 결합한 복합체를 "
                "그대로 나타내지 않습니다."
            )

        }

    return {

        "title": protein["name"],

        "function": protein.get(
            "function",
            "단백질의 생물학적 기능 정보"
        ),

        "application": (
            "단백질의 입체적 형태와 부피, 표면적을 "
            "정량화하여 구조적 특징을 비교하는 기초 자료로 "
            "활용할 수 있습니다."
        ),

        "limitation": (
            "부피와 단면 넓이만으로 단백질의 생물학적 "
            "기능을 확정할 수는 없습니다."
        )

    }


# ============================================================
# 15. 메인 타이틀
# ============================================================

st.markdown("""
<div class="hero">
    <div class="hero-tag">
        STRUCTURAL BIOINFORMATICS · CALCULUS
    </div>
    <h1>
        🧬 Protein 3D Math Analyzer
    </h1>
    <p>
        단백질의 입체적 형태를 시각화하고,
        <span class="hero-glow">미적분으로 구조와 부피를 분석</span>하는
        수학·생명과학 융합 분석 프로그램
    </p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 16. 전체 분석 단계 안내
# ============================================================

c1, c2, c3, c4 = st.columns(4)

with c1:

    step_card(
        "01 · SEARCH",
        "단백질 검색",
        "UniProt API로 단백질 이름과 서열 조회"
    )

with c2:

    step_card(
        "02 · STRUCTURE",
        "3차원 구조",
        "AlphaFold 예측 구조 자동 불러오기"
    )

with c3:

    step_card(
        "03 · GEOMETRY",
        "입체 형태 분석",
        "원자 좌표를 voxel로 변환하고 단면 계산"
    )

with c4:

    step_card(
        "04 · CALCULUS",
        "미적분 분석",
        "정적분으로 부피, 미분으로 형태 변화"
    )

st.markdown(
    """
    <div style="
        margin-top:18px;
        padding:14px 18px;
        border-radius:12px;
        background:rgba(39,101,145,0.17);
        border:1px solid rgba(116,190,239,0.24);
        color:#c5def5;
        font-size:0.88rem;">
        이 앱은 AlphaFold Database에 이미 저장된 예측 구조를 가져옵니다.
        새로운 아미노산 서열의 구조를 직접 예측하는 기능은 포함하지 않습니다.
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 17. 사이드바 분석 설정
# ============================================================

st.sidebar.markdown(
    "## ⚙️ 분석 환경 설정"
)

st.sidebar.markdown(
    "### 단면 분할 방향"
)

direction = st.sidebar.selectbox(

    "단백질의 절단 방향",

    [
        "PCA 주축",
        "X축",
        "Y축",
        "Z축"
    ],

    key="analysis_direction"

)

st.sidebar.markdown(
    "### 격자 해상도"
)

voxel_size = st.sidebar.slider(

    "격자 한 칸의 길이 (Å)",

    0.6,

    1.8,

    1.0,

    0.1,

    key="analysis_voxel"

)

st.sidebar.caption(
    "격자 간격이 작아지면 형태를 더 세밀하게 근사할 수 있지만 "
    "계산량과 메모리 사용량도 증가합니다."
)

st.sidebar.divider()

st.sidebar.markdown(
    "### 데이터 출처"
)

st.sidebar.markdown(
    """
    - UniProt REST API
    - AlphaFold Database
    - Biopython
    - NumPy / SciPy
    """
)

st.sidebar.caption(
    "모든 부피와 단면 넓이는 계산 조건에 따른 근삿값입니다."
)


# ============================================================
# 18. 단백질 검색 화면
# ============================================================

section_heading(
    "01",
    "단백질 검색 및 정보 조회",
    "한국어 이름, 영어 이름, 유전자명 또는 UniProt ID를 입력하세요."
)

with st.form("protein_search_form"):

    col1, col2 = st.columns([3, 2])

    with col1:

        search_term = st.text_input(

            "단백질 이름 또는 UniProt ID",

            value="케라틴",

            placeholder=(
                "예: 케라틴, keratin, 모발 케라틴, KRT31, P01375"
            )

        )

    with col2:

        organism_label = st.selectbox(

            "생물 종",

            list(ORGANISMS.keys()),

            index=0

        )

    submitted = st.form_submit_button(

        "🔍 단백질 검색하기",

        type="primary",

        use_container_width=True

    )


if submitted:

    for key in [
        "protein_results",
        "alphafold_models",
        "loaded_protein"
    ]:

        st.session_state.pop(
            key,
            None
        )

    try:

        with st.spinner(
            "단백질 데이터베이스 검색 중..."
        ):

            results = search_protein(

                search_term,

                ORGANISMS[organism_label]

            )

        st.session_state[
            "protein_results"
        ] = results

        if not results:

            st.warning(
                "검색 결과가 없습니다. "
                "단백질의 유전자명이나 UniProt ID를 입력해 보세요."
            )

    except Exception as error:

        st.error(
            f"단백질 검색 오류: {error}"
        )


# ============================================================
# 19. 검색 결과
# ============================================================

results = st.session_state.get(
    "protein_results",
    []
)

if results:

    section_heading(
        "02",
        "검색 결과 및 단백질 선택",
        "분석하려는 단백질을 선택하세요."
    )

    result_df = pd.DataFrame([

        {

            "단백질 이름": p["name"],

            "유전자": p["gene"],

            "UniProt ID": p["accession"],

            "생물 종": p["organism"],

            "아미노산 수": p["length"]

        }

        for p in results

    ])

    st.dataframe(

        result_df,

        use_container_width=True,

        hide_index=True,

        key="protein_results_table"

    )

    options = [

        (
            f"{p['name']} | "
            f"{p['accession']} | "
            f"{p['organism']}"
        )

        for p in results

    ]

    selected_label = st.selectbox(

        "분석할 단백질",

        options,

        key="selected_protein"

    )

    selected = results[
        options.index(selected_label)
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "UniProt ID",
        selected["accession"]
    )

    col2.metric(
        "아미노산 수",
        f"{selected['length']:,}개"
    )

    col3.metric(
        "생물 종",
        selected["organism"]
    )

    with st.expander(
        "아미노산 서열 및 기능 확인"
    ):

        st.markdown(
            "**아미노산 서열**"
        )

        st.code(
            selected["sequence"]
            or "서열 정보 없음"
        )

        st.markdown(
            "**기능 정보**"
        )

        st.write(
            selected["function"]
        )

    if st.button(

        "다음 단계: AlphaFold 구조 조회",

        type="primary",

        key="lookup_af_button"

    ):

        try:

            with st.spinner(
                "AlphaFold Database에 연결하고 있습니다..."
            ):

                models = get_alphafold_models(
                    selected["accession"]
                )

            st.session_state[
                "alphafold_models"
            ] = models

            st.session_state[
                "selected_protein_data"
            ] = selected

            st.session_state.pop(
                "loaded_protein",
                None
            )

            if not models:

                st.warning(
                    "이 단백질의 AlphaFold 예측 구조를 찾지 못했습니다."
                )

        except Exception as error:

            st.error(
                f"AlphaFold API 오류: {error}"
            )


# ============================================================
# 20. AlphaFold 모델 선택
# ============================================================

models = st.session_state.get(
    "alphafold_models",
    []
)

if models:

    section_heading(
        "03",
        "3차원 구조 모델 선택",
        "AlphaFold Database에 등록된 예측 모델을 불러옵니다."
    )

    model_labels = [

        (
            f"{m['model_id']} | "
            f"버전 {m['version'] or '?'} | "
            f"잔기 {m['start']}~{m['end']}"
        )

        for m in models

    ]

    selected_model_label = st.selectbox(

        "예측 구조 모델",

        model_labels,

        key="selected_af_model"

    )

    selected_model = models[
        model_labels.index(
            selected_model_label
        )
    ]

    model_metric = selected_model["global_metric"]

    if isinstance(
        model_metric,
        (int, float)
    ):

        st.metric(
            "전체 구조 신뢰도 관련 지표",
            f"{model_metric:.2f}"
        )

    st.caption(
        "이 값은 모델이 제공하는 구조 신뢰도 관련 지표이며 "
        "실험으로 확인된 구조 정확도나 생물학적 기능을 의미하지 않습니다."
    )

    if st.button(

        "3차원 구조 다운로드 및 분석 시작",

        type="primary",

        key="analyze_structure_button"

    ):

        try:

            with st.spinner(
                "구조 파일 다운로드 및 수학적 계산 중..."
            ):

                # 구조 다운로드
                text, fmt, url = download_structure(

                    selected_model["pdb_url"],

                    selected_model["cif_url"]

                )

                # 구조 읽기
                model = parse_model(
                    text,
                    fmt
                )

                # C-alpha 좌표
                residue_df, ca_coords, labels, confidence = (
                    extract_residues(model)
                )

                # 모든 무거운 원자 좌표
                atom_coords, atom_radii = (
                    extract_atom_data(model)
                )

                # 단면 및 부피
                shape_result = calculate_voxel_sections(

                    atom_coords,

                    atom_radii,

                    voxel_size,

                    direction

                )

                # SASA
                sasa_total, sasa_table = calculate_sasa(
                    model
                )

            st.session_state[
                "loaded_protein"
            ] = {

                "protein": st.session_state[
                    "selected_protein_data"
                ],

                "model": selected_model,

                "text": text,

                "format": fmt,

                "url": url,

                "residue_df": residue_df,

                "ca_coords": ca_coords,

                "labels": labels,

                "confidence": confidence,

                "atom_count": len(atom_coords),

                "shape": shape_result,

                "sasa_total": sasa_total,

                "sasa_table": sasa_table

            }

            st.success(
                "구조 다운로드와 분석이 완료되었습니다."
            )

        except Exception as error:

            st.error(
                f"구조 분석 오류: {error}"
            )


# ============================================================
# 21. 결과 화면
# ============================================================

loaded = st.session_state.get(
    "loaded_protein"
)

if loaded:

    protein = loaded["protein"]

    shape = loaded["shape"]

    residue_df = loaded["residue_df"]

    # 생물학적 활용 해석
    interpretation = biological_interpretation(
        protein
    )

    st.divider()

    section_heading(
        "04",
        "단백질 구조 분석 결과",
        "3차원 구조와 수학적 계산 결과를 확인합니다."
    )

    st.markdown(
        f"""
        <div style="
            padding:16px 20px;
            border-radius:14px;
            background:linear-gradient(
                100deg,
                rgba(33,115,153,0.28),
                rgba(98,65,145,0.22)
            );
            border:1px solid rgba(132,195,239,0.27);
            margin-bottom:18px;">
            <div style="font-size:1.25rem;font-weight:800;color:#ffffff;">
                {protein['name']}
            </div>
            <div style="font-size:0.85rem;color:#c1d5ed;margin-top:5px;">
                {protein['organism']} · UniProt {protein['accession']}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "아미노산 잔기",
        f"{len(residue_df):,}개"
    )

    c2.metric(
        "분석 원자",
        f"{loaded['atom_count']:,}개"
    )

    c3.metric(
        "근사 부피",
        f"{shape['volume']:,.1f} Å³"
    )

    c4.metric(
        "격자 간격",
        f"{shape['spacing']:.2f} Å"
    )

    tabs = st.tabs([

        "🧬 3차원 구조",

        "∫ 단면 넓이 · 부피",

        "∂ 변화율 · 극값",

        "◉ 표면적 · 신뢰도",

        "📐 계산 과정 · 활용"

    ])


    # ========================================================
    # TAB 1. 3차원 구조
    # ========================================================

    with tabs[0]:

        section_heading(
            "01",
            "단백질 3차원 구조",
            "원자 좌표와 AlphaFold 예측 신뢰도를 시각화합니다."
        )

        fig = go.Figure()

        fig.add_trace(

            go.Scatter3d(

                x=loaded["ca_coords"][:, 0],

                y=loaded["ca_coords"][:, 1],

                z=loaded["ca_coords"][:, 2],

                mode="lines+markers",

                text=loaded["labels"],

                customdata=loaded["confidence"],

                hovertemplate=(
                    "%{text}<br>"
                    "pLDDT: %{customdata:.1f}"
                    "<extra></extra>"
                ),

                line={
                    "color": "#7fa1c5",
                    "width": 4
                },

                marker={

                    "size": 3,

                    "color": loaded["confidence"],

                    "colorscale": "Turbo",

                    "cmin": 0,

                    "cmax": 100,

                    "colorbar": {
                        "title": "pLDDT"
                    }

                },

                name="Cα 원자"

            )

        )

        fig.update_layout(

            title="단백질 3차원 구조",

            height=650,

            paper_bgcolor="rgba(0,0,0,0)",

            plot_bgcolor="rgba(0,0,0,0)",

            font_color="#eaf4ff",

            scene={

                "xaxis_title": "X (Å)",

                "yaxis_title": "Y (Å)",

                "zaxis_title": "Z (Å)",

                "aspectmode": "data",

                "bgcolor": "rgba(13,27,50,0.8)"

            }

        )

        st.plotly_chart(

            fig,

            use_container_width=True,

            key="protein_structure_3d"

        )

        st.download_button(

            "3차원 구조 파일 다운로드",

            data=loaded["text"],

            file_name=(
                f"{protein['accession']}_structure."
                f"{loaded['format']}"
            ),

            mime="text/plain",

            key="structure_download"

        )

        st.caption(
            "Cα 원자의 연결을 통해 단백질 골격을 나타냈습니다. "
            "색은 AlphaFold의 pLDDT 값을 나타냅니다."
        )


    # ========================================================
    # TAB 2. 정적분과 단면 넓이
    # ========================================================

    with tabs[1]:

        section_heading(
            "02",
            "정적분을 이용한 단백질 부피 분석",
            "실제 원자 좌표에서 단면 넓이를 구하고 전체 부피를 근사합니다."
        )

        st.markdown(
            """
            <div class="step-card">
                <div class="step-number">STEP A · CROSS SECTION</div>
                <div class="step-title">단면 넓이 계산</div>
                <div class="step-desc">
                    각 단면에서 단백질이 차지하는 격자 칸을 세어 넓이를 구합니다.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.latex(
            r"A_i=N_i(\Delta x)^2"
        )

        st.write(
            "Nᵢ는 해당 단면에서 단백질이 차지하는 격자 칸의 개수입니다."
        )

        area_fig = go.Figure()

        area_fig.add_trace(

            go.Scatter(

                x=shape["x"],

                y=shape["area"],

                mode="lines",

                fill="tozeroy",

                line={
                    "color": "#4cd7ef",
                    "width": 3
                },

                fillcolor="rgba(76,215,239,0.19)",

                name="단면 넓이"

            )

        )

        area_fig.update_layout(

            title="위치에 따른 단면 넓이",

            xaxis_title="단면 위치 (Å)",

            yaxis_title="단면 넓이 (Å²)",

            height=430,

            paper_bgcolor="rgba(0,0,0,0)",

            plot_bgcolor="rgba(16,32,58,0.6)",

            font_color="#eaf4ff"

        )

        st.plotly_chart(

            area_fig,

            use_container_width=True,

            key="cross_section_area_graph"

        )

        st.markdown(
            """
            <div class="step-card">
                <div class="step-number">STEP B · INTEGRATION</div>
                <div class="step-title">단면 넓이의 누적과 전체 부피 계산</div>
                <div class="step-desc">
                    얇은 단면들의 넓이를 누적하여 3차원 부피를 근사합니다.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.latex(
            r"V=\int_a^b A(x)\,dx"
        )

        st.latex(
            r"V\approx\sum_{i=1}^{n}A_i\Delta x"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "단면 개수",
            f"{len(shape['area']):,}개"
        )

        c2.metric(
            "근사 부피",
            f"{shape['volume']:,.2f} Å³"
        )

        c3.metric(
            "점유 격자 수",
            f"{shape['voxel_count']:,}개"
        )

        st.info(
            f"현재 계산의 격자 간격은 "
            f"{shape['spacing']:.2f} Å이며, "
            f"부피는 격자 점유 공간을 바탕으로 근사했습니다."
        )

        st.divider()

        section_heading(
            "03",
            "원하는 위치의 실제 단면 확인",
            "슬라이더를 조절해 단백질을 여러 위치에서 잘라 봅니다."
        )

        # ----------------------------------------------------
        # 중요: 선택 번호는 잘라낸 배열의 순서로 관리
        # ----------------------------------------------------

        selected_position = st.slider(

            "단면 선택 번호",

            min_value=0,

            max_value=len(shape["slice_indices"]) - 1,

            value=(
                len(shape["slice_indices"]) // 2
            ),

            key="selected_slice_position"

        )

        # 원래 3차원 격자의 인덱스로 변환
        original_index = int(
            shape["slice_indices"][selected_position]
        )

        # 잘라낸 단면 배열의 순서로 넓이 조회
        # 이 방식이 이전 KeyError 수정의 핵심
        selected_area = float(
            shape["area"][selected_position]
        )

        selected_x = float(
            shape["x"][selected_position]
        )

        # 실제 3차원 격자에서 단면 추출
        slice_data = np.take(

            shape["occupied"],

            original_index,

            axis=shape["axis_index"]

        )

        plane0, plane1 = shape["plane_axes"]

        slice_fig = go.Figure(

            data=go.Heatmap(

                z=slice_data.T.astype(int),

                x=shape["axes"][plane0],

                y=shape["axes"][plane1],

                colorscale=[

                    [0, "#13233d"],

                    [1, "#4bd7ee"]

                ],

                showscale=False,

                hovertemplate=(
                    "X: %{x:.2f}<br>"
                    "Y: %{y:.2f}<extra></extra>"
                )

            )

        )

        slice_fig.update_layout(

            title=(
                f"선택한 단면 · 위치 {selected_x:.2f} Å"
            ),

            xaxis_title="단면 좌표 (Å)",

            yaxis_title="단면 좌표 (Å)",

            height=440,

            paper_bgcolor="rgba(0,0,0,0)",

            plot_bgcolor="rgba(16,32,58,0.5)",

            font_color="#eaf4ff"

        )

        st.plotly_chart(

            slice_fig,

            use_container_width=True,

            key="selected_slice_visualization"

        )

        st.metric(
            "선택한 단면의 넓이",
            f"{selected_area:.2f} Å²"
        )

        st.caption(
            "밝은 영역은 단백질의 원자 구가 차지하는 공간의 격자 근사입니다."
        )

        section_df = pd.DataFrame({

            "위치 (Å)": shape["x"],

            "단면 넓이 (Å²)": shape["area"]

        })

        st.dataframe(

            section_df,

            use_container_width=True,

            hide_index=True,

            key="section_result_table"

        )

        st.download_button(

            "단면 넓이 데이터 CSV 저장",

            section_df.to_csv(
                index=False,
                encoding="utf-8-sig"
            ),

            file_name="protein_cross_sections.csv",

            key="download_sections"

        )


    # ========================================================
    # TAB 3. 미분과 형태 변화
    # ========================================================

    with tabs[2]:

        section_heading(
            "04",
            "미분을 이용한 형태 변화 분석",
            "위치에 따른 단면 넓이의 변화율을 분석합니다."
        )

        st.markdown(
            """
            <div class="step-card">
                <div class="step-number">STEP C · NUMERICAL DIFFERENTIATION</div>
                <div class="step-title">단면 넓이의 변화율 계산</div>
                <div class="step-desc">
                    앞뒤 단면 넓이의 차이를 통해 형태가 변화하는 방향과 정도를 구합니다.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.latex(
            r"A'(x)=\frac{dA(x)}{dx}"
        )

        st.latex(
            r"A'(x_i)\approx"
            r"\frac{A(x_{i+1})-A(x_{i-1})}{2\Delta x}"
        )

        derivative_fig = go.Figure()

        derivative_fig.add_trace(

            go.Scatter(

                x=shape["x"],

                y=shape["derivative"],

                mode="lines",

                line={
                    "color": "#c49aff",
                    "width": 3
                },

                fill="tozeroy",

                fillcolor="rgba(171,119,247,0.13)",

                name="단면 넓이 변화율"

            )

        )

        derivative_fig.add_hline(

            y=0,

            line_dash="dash",

            line_color="#f2d38a"

        )

        derivative_fig.update_layout(

            title="위치별 단면 넓이 변화율",

            xaxis_title="단면 위치 (Å)",

            yaxis_title="변화율 (Å)",

            height=440,

            paper_bgcolor="rgba(0,0,0,0)",

            plot_bgcolor="rgba(16,32,58,0.6)",

            font_color="#eaf4ff"

        )

        st.plotly_chart(

            derivative_fig,

            use_container_width=True,

            key="section_derivative_graph"

        )

        max_index = int(
            np.argmax(shape["derivative"])
        )

        min_index = int(
            np.argmin(shape["derivative"])
        )

        c1, c2 = st.columns(2)

        c1.metric(

            "가장 빠르게 넓어지는 위치",

            f"{shape['x'][max_index]:.2f} Å",

            f"{shape['derivative'][max_index]:.2f} Å"

        )

        c2.metric(

            "가장 빠르게 좁아지는 위치",

            f"{shape['x'][min_index]:.2f} Å",

            f"{shape['derivative'][min_index]:.2f} Å"

        )

        st.markdown("### 단면 넓이의 극값 후보")

        maxima = [

            round(
                float(shape["x"][i]),
                2
            )

            for i in range(
                1,
                len(shape["area"]) - 1
            )

            if (
                shape["area"][i] > shape["area"][i - 1]
                and shape["area"][i] >= shape["area"][i + 1]
            )

        ]

        minima = [

            round(
                float(shape["x"][i]),
                2
            )

            for i in range(
                1,
                len(shape["area"]) - 1
            )

            if (
                shape["area"][i] < shape["area"][i - 1]
                and shape["area"][i] <= shape["area"][i + 1]
            )

        ]

        c1, c2 = st.columns(2)

        with c1:

            st.write("극대 후보 위치")

            st.write(
                maxima[:10]
                if maxima else "뚜렷한 극대 후보 없음"
            )

        with c2:

            st.write("극소 후보 위치")

            st.write(
                minima[:10]
                if minima else "뚜렷한 극소 후보 없음"
            )

        st.caption(
            "수치 미분과 극값 후보는 격자 간격과 방향에 영향을 받습니다. "
            "기하학적 형태의 변화이지 생물학적 기능의 변화율은 아닙니다."
        )

        derivative_df = pd.DataFrame({

            "위치 (Å)": shape["x"],

            "단면 넓이 (Å²)": shape["area"],

            "단면 넓이 변화율 (Å)": shape["derivative"]

        })

        st.dataframe(

            derivative_df,

            use_container_width=True,

            hide_index=True,

            key="derivative_table"

        )

        st.download_button(

            "변화율 분석 데이터 CSV 저장",

            derivative_df.to_csv(
                index=False,
                encoding="utf-8-sig"
            ),

            file_name="protein_derivative.csv",

            key="download_derivative"

        )


    # ========================================================
    # TAB 4. SASA 및 pLDDT
    # ========================================================

    with tabs[3]:

        section_heading(
            "05",
            "표면적과 구조 예측 신뢰도",
            "단백질 표면 및 AI 구조 예측의 신뢰도를 확인합니다."
        )

        st.metric(

            "전체 SASA",

            f"{loaded['sasa_total']:,.2f} Å²"

        )

        st.write(
            "SASA는 단백질 표면 중 용매가 접근할 수 있는 면적입니다. "
            "단백질 표면의 노출 특성을 파악하는 데 활용할 수 있습니다."
        )

        if not loaded["sasa_table"].empty:

            sasa_fig = px.line(

                loaded["sasa_table"],

                x="잔기 번호",

                y="SASA (Å²)",

                title="아미노산별 용매 접근 가능 표면적",

                color="체인"

            )

            sasa_fig.update_layout(

                paper_bgcolor="rgba(0,0,0,0)",

                plot_bgcolor="rgba(16,32,58,0.6)",

                font_color="#eaf4ff"

            )

            st.plotly_chart(

                sasa_fig,

                use_container_width=True,

                key="sasa_graph"

            )

            st.dataframe(

                loaded["sasa_table"],

                use_container_width=True,

                hide_index=True,

                key="sasa_table"

            )

        st.divider()

        st.subheader(
            "AlphaFold pLDDT"
        )

        st.write(
            "pLDDT는 각 아미노산 위치의 국소 구조 예측 신뢰도를 나타냅니다."
        )

        plddt_fig = px.line(

            residue_df,

            x="순번",

            y="pLDDT",

            hover_data=["잔기"],

            title="아미노산 위치별 구조 예측 신뢰도"

        )

        plddt_fig.update_yaxes(
            range=[0, 100]
        )

        plddt_fig.update_layout(

            paper_bgcolor="rgba(0,0,0,0)",

            plot_bgcolor="rgba(16,32,58,0.6)",

            font_color="#eaf4ff"

        )

        st.plotly_chart(

            plddt_fig,

            use_container_width=True,

            key="plddt_graph"

        )

        st.metric(

            "평균 pLDDT",

            f"{np.mean(loaded['confidence']):.2f}"

        )

        st.caption(
            "pLDDT는 구조 예측의 신뢰도 지표이며 "
            "실험적 정확도나 단백질 기능을 직접 증명하지 않습니다."
        )


    # ========================================================
    # TAB 5. 수학적 계산 과정과 생명과학적 활용
    # ========================================================

    with tabs[4]:

        section_heading(
            "06",
            "수학적 계산 과정",
            "프로그램에서 실제로 적용한 수학적 원리를 확인합니다."
        )

        st.markdown("### ① 원자 좌표와 3차원 공간 표현")

        st.write(
            "단백질의 원자는 3차원 공간의 한 점으로 표현할 수 있으며, "
            "각 원자의 종류에 따라 반데르발스 반지름을 부여합니다."
        )

        st.latex(
            r"(x-x_i)^2+(y-y_i)^2+(z-z_i)^2\leq r_i^2"
        )

        st.write(
            "이 부등식을 만족하는 공간을 원자 i가 차지하는 영역으로 "
            "근사합니다. 여러 원자의 영역을 합쳐 단백질의 전체적인 "
            "입체 형태를 구성합니다."
        )

        st.markdown("### ② 단면 넓이 계산")

        st.write(
            "단백질을 일정한 간격의 단면으로 나누고, "
            "각 단면에서 단백질이 차지하는 격자 수를 계산합니다."
        )

        st.latex(
            r"A_i=N_i(\Delta x)^2"
        )

        st.write(
            f"현재 격자 간격은 {shape['spacing']:.2f} Å이고, "
            f"단면 개수는 {len(shape['area'])}개입니다."
        )

        st.markdown("### ③ 정적분을 이용한 부피")

        st.write(
            "위치에 따른 단면 넓이를 누적하면 전체 부피를 계산할 수 있습니다."
        )

        st.latex(
            r"V=\int_a^b A(x)\,dx"
        )

        st.latex(
            r"V\approx\sum_{i=1}^{n}A_i\Delta x"
        )

        st.write(
            f"현재 계산된 근사 부피는 "
            f"**{shape['volume']:,.2f} Å³**입니다."
        )

        st.write(
            "컴퓨터에서는 연속적인 적분 대신 작은 구간으로 나누어 "
            "넓이를 합산하는 리만 합의 원리를 사용합니다."
        )

        st.markdown("### ④ 미분을 이용한 형태 변화")

        st.write(
            "단면 넓이를 위치 x에 대한 함수 A(x)로 정의하면, "
            "도함수는 위치에 따른 넓이의 변화율을 나타냅니다."
        )

        st.latex(
            r"A'(x)=\frac{dA(x)}{dx}"
        )

        st.latex(
            r"A'(x_i)\approx"
            r"\frac{A(x_{i+1})-A(x_{i-1})}{2\Delta x}"
        )

        st.write(
            "도함수 값이 양수이면 단면 넓이가 증가하는 방향이고, "
            "음수이면 감소하는 방향입니다."
        )

        st.markdown("### ⑤ 미분과 적분의 관계")

        st.write(
            "위치 x까지 누적된 부피를 V(x)라고 하면 "
            "정적분으로 표현할 수 있습니다."
        )

        st.latex(
            r"V(x)=\int_a^x A(t)\,dt"
        )

        st.latex(
            r"V'(x)=A(x)"
        )

        st.write(
            "즉, 누적된 부피를 미분하면 해당 위치에서의 "
            "단면 넓이를 얻을 수 있습니다."
        )

        st.divider()

        section_heading(
            "07",
            "생명과학적 활용과 연구 의의",
            "단백질의 구조적 특성 분석이 생명과학 연구에서 갖는 의미입니다."
        )

        interpretation = biological_interpretation(
            protein
        )

        st.markdown(
            f"### {interpretation['title']}"
        )

        st.markdown("**생물학적 기능**")

        st.write(
            interpretation["function"]
        )

        st.markdown("**구조 분석의 활용 가능성**")

        st.write(
            interpretation["application"]
        )

        st.markdown("**해석의 한계**")

        st.warning(
            interpretation["limitation"]
        )

        st.markdown("### 관련 연구 분야")

        st.write(
            "이번 분석은 구조생물학과 구조 생물정보학의 연구 방법과 "
            "밀접하게 연결됩니다. 단백질의 원자 좌표와 입체적 형태를 "
            "수치화하면 구조적 특징을 비교하고 구조와 기능의 관계를 "
            "탐색하는 기초 자료로 활용할 수 있습니다."
        )

        st.write(
            "또한 단백질 바이오의약품의 특성 분석과 품질 평가를 "
            "이해하기 위한 기초적인 구조 분석 경험으로 확장할 수 있습니다."
        )

        st.info(
            "단면 넓이와 부피만으로 단백질의 기능, 강도, 안정성, "
            "항체 결합 친화도를 직접 판단할 수는 없습니다. "
            "실제 기능과 연결하려면 단백질의 조립 상태, "
            "상호작용 및 실험 자료가 필요합니다."
        )


# ============================================================
# 22. 최종 안내
# ============================================================

st.divider()

st.markdown(
    """
    <div style="
        padding:24px;
        border:1px solid rgba(130,190,235,0.25);
        border-radius:17px;
        background:linear-gradient(
            110deg,
            rgba(20,65,90,0.48),
            rgba(51,37,89,0.48)
        );
    ">
        <div style="
            font-size:0.76rem;
            letter-spacing:2px;
            color:#82e1f3;
            font-weight:800;">
            RESEARCH SUMMARY
        </div>
        <div style="
            font-size:1.3rem;
            font-weight:800;
            color:#ffffff;
            margin-top:9px;">
            단백질의 입체적 형태를 미적분으로 해석하다
        </div>
        <div style="
            color:#c1d2e9;
            line-height:1.8;
            margin-top:10px;">
            원자들의 공간좌표를 바탕으로 단백질의 형태를 격자로 근사하고,
            정적분으로 전체 부피를 계산하며,
            미분으로 위치에 따른 단면 넓이의 변화율을 분석합니다.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.caption(
    "Protein 3D Math Analyzer · "
    "UniProt API · AlphaFold Database · "
    "Biopython · NumPy · SciPy · Plotly"
)
