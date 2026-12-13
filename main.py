
import io
import os
import re
import copy

import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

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

TAXONOMY_SEARCH = (
    "https://rest.uniprot.org/taxonomy/search"
)

ALPHAFOLD_API = (
    "https://alphafold.ebi.ac.uk/api/prediction"
)

AA_MAP = {
    "ALA": "A", "ARG": "R", "ASN": "N",
    "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H",
    "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M"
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

KOREAN_ALIASES = {
    "케라틴": "keratin",
    "모발케라틴": "keratin",
    "머리카락케라틴": "keratin",
    "인슐린": "insulin",
    "헤모글로빈": "hemoglobin",
    "콜라겐": "collagen",
    "액틴": "actin",
    "미오신": "myosin",
    "튜불린": "tubulin",
    "종양괴사인자": "TNF",
    "종양괴사인자알파": "TNF",
    "티엔에프알파": "TNF"
}

ORGANISM_ALIASES = {
    "사람": "Homo sapiens",
    "인간": "Homo sapiens",
    "소": "Bos taurus",
    "생쥐": "Mus musculus",
    "마우스": "Mus musculus",
    "랫트": "Rattus norvegicus",
    "대장균": "Escherichia coli",
    "효모": "Saccharomyces cerevisiae",
    "닭": "Gallus gallus",
    "돼지": "Sus scrofa",
    "개": "Canis lupus familiaris"
}


# ============================================================
# 2. 밝은 과학 테마 디자인
# ============================================================

st.markdown("""
<style>

/* 전체 배경 */
.stApp {
    background:
        radial-gradient(
            ellipse at 5% 5%,
            rgba(151, 214, 240, 0.38),
            transparent 37%
        ),
        radial-gradient(
            ellipse at 95% 12%,
            rgba(206, 187, 240, 0.34),
            transparent 35%
        ),
        radial-gradient(
            ellipse at 55% 100%,
            rgba(158, 224, 215, 0.30),
            transparent 40%
        ),
        linear-gradient(
            135deg,
            #eef6ff 0%,
            #f7f8ff 48%,
            #edf6fc 100%
        );
    color: #243b56;
}

/* 은은한 과학적 입자 배경 */
.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    opacity: 0.18;
    background-image:
        radial-gradient(
            2px 2px at 10% 20%,
            #649bc4 99%,
            transparent
        ),
        radial-gradient(
            2px 2px at 40% 55%,
            #a58aca 99%,
            transparent
        ),
        radial-gradient(
            2px 2px at 80% 30%,
            #73b9c3 99%,
            transparent
        );
    background-size: 180px 180px;
}

[data-testid="stAppViewContainer"] {
    background: transparent;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 4rem;
    position: relative;
    z-index: 1;
}

/* 상단 */
[data-testid="stHeader"] {
    background: rgba(245, 250, 255, 0.75);
}

/* 사이드바 */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #e5effa,
        #edf0fb
    );
    border-right: 1px solid #d3e1f0;
}

[data-testid="stSidebar"] * {
    color: #29425f;
}

/* 글자 */
h1, h2, h3, h4, p, label {
    color: #263e5b !important;
}

[data-testid="stCaptionContainer"] {
    color: #60758d !important;
}

/* 메인 제목 */
.hero {
    padding: 34px;
    border: 1px solid #d8e6f5;
    border-radius: 22px;
    background:
        radial-gradient(
            ellipse at 88% 15%,
            rgba(193, 177, 238, 0.35),
            transparent 45%
        ),
        linear-gradient(
            120deg,
            rgba(255,255,255,0.97),
            rgba(236,246,255,0.97)
        );
    box-shadow:
        0 12px 38px rgba(80, 115, 160, 0.12),
        inset 0 1px rgba(255,255,255,0.9);
    margin-bottom: 26px;
}

.hero-tag {
    color: #398bac;
    font-size: 0.78rem;
    font-weight: 800;
    letter-spacing: 3px;
}

.hero h1 {
    color: #203f63 !important;
    font-size: 2.25rem;
    font-weight: 850;
    margin: 12px 0;
}

.hero p {
    color: #5c7390 !important;
    line-height: 1.8;
}

/* 단계 카드 */
.step-card {
    padding: 18px;
    min-height: 125px;
    background: rgba(255,255,255,0.86);
    border: 1px solid #dce8f4;
    border-radius: 15px;
    box-shadow: 0 5px 20px rgba(80,115,160,0.08);
}

.step-number {
    color: #388da9;
    font-size: 0.75rem;
    font-weight: 800;
    letter-spacing: 2px;
}

.step-title {
    color: #294765;
    font-size: 1rem;
    font-weight: 800;
    margin-top: 9px;
}

.step-desc {
    color: #6a7f98;
    font-size: 0.8rem;
    margin-top: 6px;
}

/* 섹션 제목 */
.section-card {
    padding: 15px 19px;
    border-left: 4px solid #47adc2;
    border-radius: 5px 13px 13px 5px;
    background: linear-gradient(
        90deg,
        rgba(93,180,204,0.14),
        rgba(153,142,210,0.06)
    );
    margin: 23px 0 17px 0;
}

.section-card h3 {
    color: #294967 !important;
    margin: 0;
    font-size: 1.15rem;
}

.section-card p {
    color: #6c829b !important;
    margin: 4px 0 0 0;
    font-size: 0.8rem;
}

/* 입력 */
.stTextInput input {
    background: #ffffff !important;
    color: #263e5b !important;
    border: 1px solid #cbdcec !important;
    border-radius: 10px !important;
}

.stSelectbox [data-baseweb="select"] {
    background: white !important;
}

.stSelectbox [data-baseweb="select"] * {
    color: #263e5b !important;
}

/* 버튼 */
.stButton button,
.stFormSubmitButton button,
.stDownloadButton button {
    color: white !important;
    background: linear-gradient(
        110deg,
        #438eae,
        #8071b6
    ) !important;
    border: 1px solid rgba(255,255,255,0.5) !important;
    border-radius: 10px !important;
    min-height: 42px;
    font-weight: 700;
    transition: 0.2s;
}

.stButton button:hover,
.stFormSubmitButton button:hover,
.stDownloadButton button:hover {
    box-shadow: 0 0 18px rgba(86,164,197,0.28);
    border-color: #83c7dc !important;
}

/* 수치 카드 */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.92);
    border: 1px solid #d7e5f2;
    border-radius: 15px;
    padding: 17px;
    box-shadow: 0 4px 16px rgba(75,110,150,0.07);
}

[data-testid="stMetricLabel"] {
    color: #607b97 !important;
}

[data-testid="stMetricValue"] {
    color: #285276 !important;
}

/* 탭 */
.stTabs [data-baseweb="tab-list"] {
    gap: 7px;
    background: rgba(223,237,249,0.75);
    padding: 8px;
    border: 1px solid #d7e6f3;
    border-radius: 13px;
}

.stTabs [data-baseweb="tab"] {
    color: #476681;
    background: rgba(255,255,255,0.7);
    border-radius: 9px;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(
        120deg,
        #6bb2c9,
        #9385c5
    ) !important;
    color: white !important;
}

/* 데이터 표 */
[data-testid="stDataFrame"] {
    background: white;
    border: 1px solid #d8e6f2;
    border-radius: 11px;
    overflow: hidden;
}

/* 설명창 */
[data-testid="stExpander"] {
    background: rgba(255,255,255,0.85);
    border: 1px solid #d9e7f3;
    border-radius: 12px;
}

/* 구분선 */
hr {
    border-color: #dbe6f1;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. 화면 구성 함수
# ============================================================

def section_heading(number, title, description=""):

    st.markdown(
        f"""
        <div class="section-card">
            <h3>{number} · {title}</h3>
            <p>{description}</p>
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
# 4. 검색어 변환
# ============================================================

def normalize_text(text):

    return re.sub(
        r"[\s_\-]+",
        "",
        str(text).strip().lower()
    )


def normalize_protein_name(text):

    key = normalize_text(text)

    return KOREAN_ALIASES.get(
        key,
        "keratin" if "케라틴" in text else text.strip()
    )


def normalize_organism(text):

    text = str(text or "").strip()

    if not text:
        return ""

    match = re.search(
        r"\(([^)]+)\)",
        text
    )

    if match:
        text = match.group(1)

    key = normalize_text(text)

    return ORGANISM_ALIASES.get(
        key,
        text
    )


# ============================================================
# 5. 생물 종 검색
# ============================================================

@st.cache_data(ttl=86400, show_spinner=False)
def resolve_taxonomy(organism):

    organism = normalize_organism(
        organism
    )

    if not organism:
        return None, "전체 생물 종"

    if organism.isdigit():

        return organism, organism

    response = requests.get(

        TAXONOMY_SEARCH,

        params={
            "query": organism,
            "format": "json",
            "size": 10
        },

        timeout=30

    )

    response.raise_for_status()

    entries = response.json().get(
        "results", []
    )

    if not entries:

        raise ValueError(
            f"'{organism}'에 해당하는 생물 종을 찾지 못했습니다."
        )

    exact = [

        item for item in entries

        if item.get(
            "scientificName", ""
        ).lower() == organism.lower()

    ]

    result = exact[0] if exact else entries[0]

    return (

        str(result["taxonId"]),

        result.get(
            "scientificName",
            organism
        )

    )


# ============================================================
# 6. UniProt 단백질 검색
# ============================================================

@st.cache_data(ttl=86400, show_spinner=False)
def get_uniprot_entry(accession):

    response = requests.get(

        f"{UNIPROT_ENTRY}/{accession}.json",

        headers={
            "Accept": "application/json"
        },

        timeout=30

    )

    response.raise_for_status()

    item = response.json()

    description = item.get(
        "proteinDescription", {}
    )

    name = (

        description.get(
            "recommendedName", {}
        )
        .get(
            "fullName", {}
        )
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

        for g in item.get("genes", [])

    ]

    genes = [
        x for x in genes if x
    ]

    organism = item.get(
        "organism", {}
    )

    sequence = item.get(
        "sequence", {}
    )

    function = "등록된 기능 정보가 없습니다."

    for comment in item.get("comments", []):

        if comment.get(
            "commentType"
        ) == "FUNCTION":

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
            or item.get("uniProtkbId", accession)
        ),

        "gene": (
            ", ".join(genes)
            if genes else "정보 없음"
        ),

        "organism": organism.get(
            "scientificName",
            "정보 없음"
        ),

        "taxon": organism.get(
            "taxonId"
        ),

        "length": sequence.get(
            "length", 0
        ),

        "sequence": sequence.get(
            "value", ""
        ),

        "function": function

    }


@st.cache_data(ttl=1800, show_spinner=False)
def search_uniprot(term, taxon_id=None):

    term = normalize_protein_name(
        term
    )

    if re.fullmatch(
        r"[A-Z0-9]{6,10}",
        term.upper()
    ):

        item = get_uniprot_entry(
            term.upper()
        )

        if (
            taxon_id is None
            or str(item["taxon"]) == str(taxon_id)
        ):

            return [item]

        return []

    variants = [

        f'protein_name:"{term}"',

        f"gene:{term}",

        term

    ]

    found = {}

    for query_part in variants:

        query = f"({query_part})"

        if taxon_id:

            query += (
                f" AND organism_id:{taxon_id}"
            )

        params = {

            "query": query,

            "format": "json",

            "size": 30,

            "fields": (
                "accession,id,protein_name,"
                "gene_names,organism_name,length"
            )

        }

        try:

            response = requests.get(

                UNIPROT_SEARCH,

                params=params,

                headers={
                    "Accept": "application/json"
                },

                timeout=30

            )

            response.raise_for_status()

            entries = response.json().get(
                "results", []
            )

            for entry in entries:

                acc = entry.get(
                    "primaryAccession"
                )

                if not acc:
                    continue

                description = entry.get(
                    "proteinDescription", {}
                )

                name = (

                    description.get(
                        "recommendedName", {}
                    )
                    .get(
                        "fullName", {}
                    )
                    .get("value")

                    or entry.get(
                        "uniProtkbId",
                        acc
                    )

                )

                genes = [

                    g.get(
                        "geneName", {}
                    ).get("value", "")

                    for g in entry.get("genes", [])

                ]

                genes = [
                    g for g in genes if g
                ]

                found[acc] = {

                    "accession": acc,

                    "name": name,

                    "gene": (
                        ", ".join(genes)
                        if genes else "정보 없음"
                    ),

                    "organism": entry.get(
                        "organism", {}
                    ).get(
                        "scientificName",
                        "정보 없음"
                    ),

                    "taxon": entry.get(
                        "organism", {}
                    ).get(
                        "taxonId"
                    ),

                    "length": entry.get(
                        "sequence", {}
                    ).get("length", 0)

                }

            if found:
                break

        except requests.RequestException:

            continue

    return list(found.values())


# ============================================================
# 7. AlphaFold 데이터 검색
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

    data = response.json()

    if isinstance(data, dict):
        data = [data]

    results = []

    for item in data:

        results.append({

            "model_id": (
                item.get("modelEntityId")
                or item.get("entryId")
                or "Unknown"
            ),

            "version": item.get(
                "latestVersion"
            ),

            "pdb_url": item.get(
                "pdbUrl"
            ),

            "cif_url": item.get(
                "cifUrl"
            ),

            "sequence": (
                item.get("sequence")
                or item.get("uniprotSequence")
                or ""
            )

        })

    return results


# ============================================================
# 8. 구조 파일 다운로드
# ============================================================

@st.cache_data(ttl=86400, show_spinner=False)
def download_structure(pdb_url, cif_url):

    for url, fmt in [

        (cif_url, "cif"),

        (pdb_url, "pdb")

    ]:

        if not url:
            continue

        try:

            response = requests.get(
                url,
                timeout=60
            )

            response.raise_for_status()

            return (
                response.text,
                fmt,
                url
            )

        except requests.RequestException:

            continue

    raise RuntimeError(
        "구조 파일 다운로드에 실패했습니다."
    )


# ============================================================
# 9. OpenProtein ESMFold 예측
# ============================================================

def get_openprotein_credentials():

    try:

        username = st.secrets[
            "OPENPROTEIN_USERNAME"
        ]

        password = st.secrets[
            "OPENPROTEIN_PASSWORD"
        ]

    except Exception:

        username = os.getenv(
            "OPENPROTEIN_USERNAME"
        )

        password = os.getenv(
            "OPENPROTEIN_PASSWORD"
        )

    return username, password


def predict_new_structure(sequence):

    sequence = re.sub(
        r"\s+",
        "",
        sequence.upper()
    )

    valid = set(
        "ACDEFGHIKLMNPQRSTVWYX"
    )

    if not sequence:

        raise ValueError(
            "아미노산 서열이 비어 있습니다."
        )

    if set(sequence) - valid:

        raise ValueError(
            "올바르지 않은 아미노산 코드가 포함되어 있습니다."
        )

    if len(sequence) > 1024:

        raise ValueError(
            "ESMFold는 최대 1,024개 아미노산 길이의 "
            "단일 서열 예측에 사용합니다."
        )

    username, password = get_openprotein_credentials()

    if not username or not password:

        raise ValueError(
            "OpenProtein 계정 인증 정보가 필요합니다."
        )

    try:

        import openprotein

    except ImportError:

        raise ImportError(
            "openprotein-python 설치가 필요합니다."
        )

    session = openprotein.connect(
        username=username,
        password=password
    )

    model = session.fold.esmfold

    job = model.fold(
        [sequence.encode()],
        num_recycles=1
    )

    completed = job.wait_until_done(
        timeout=900
    )

    if not completed:

        raise RuntimeError(
            "구조 예측 시간이 초과되었습니다."
        )

    results = job.get()

    if not results:

        raise RuntimeError(
            "예측 결과가 반환되지 않았습니다."
        )

    structure = results[0]

    cif_text = structure.to_string(
        format="cif"
    )

    if not cif_text.strip():

        raise RuntimeError(
            "예측된 구조 파일이 비어 있습니다."
        )

    return cif_text


# ============================================================
# 10. 구조 파일 읽기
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
            "구조 모델을 찾을 수 없습니다."
        )

    return models[0]


# ============================================================
# 11. 원자 좌표 추출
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
                    atom.coord.astype(float)
                )

                radii.append(
                    VDW_RADII.get(
                        element,
                        1.70
                    )
                )

    if not coordinates:

        raise ValueError(
            "원자 좌표를 찾을 수 없습니다."
        )

    return (
        np.asarray(coordinates),
        np.asarray(radii)
    )


# ============================================================
# 12. 아미노산 좌표 추출
# ============================================================

def extract_residues(model):

    rows = []

    coords = []
    labels = []
    chains = []
    scores = []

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

            score = float(
                ca.bfactor
            )

            coords.append(
                ca.coord.astype(float)
            )

            labels.append(label)

            chains.append(chain.id)

            scores.append(score)

            rows.append({

                "순번": index,

                "체인": chain.id,

                "아미노산": aa,

                "잔기 번호": number,

                "표시 이름": label,

                "구조 점수(B-factor)": score

            })

    if not rows:

        raise ValueError(
            "Cα 원자를 찾을 수 없습니다."
        )

    return (

        pd.DataFrame(rows),

        np.asarray(coords),

        labels,

        chains,

        np.asarray(scores)

    )


# ============================================================
# 13. 좌표 방향 설정
# ============================================================

def transform_coordinates(coords, direction):

    center = coords.mean(axis=0)

    centered = coords - center

    if direction == "가장 긴 주축":

        _, _, vt = np.linalg.svd(
            centered,
            full_matrices=False
        )

        basis = vt

        axis_index = 0

        axis_name = "가장 긴 주축"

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
# 14. 3차원 단백질 격자 및 단면 계산
# ============================================================

def calculate_sections(
    atom_coords,
    atom_radii,
    voxel_size,
    direction,
    max_voxels=400000
):

    transformed, axis_index, axis_name = (
        transform_coordinates(
            atom_coords,
            direction
        )
    )

    spacing = float(voxel_size)

    max_radius = float(
        atom_radii.max()
    )

    minimum = (
        transformed.min(axis=0)
        - max_radius
        - spacing
    )

    maximum = (
        transformed.max(axis=0)
        + max_radius
        + spacing
    )

    shape = np.ceil(
        (maximum - minimum) / spacing
    ).astype(int)

    shape = np.maximum(shape, 1)

    # 메모리 제한
    while int(np.prod(shape)) > max_voxels:

        spacing *= 1.15

        minimum = (
            transformed.min(axis=0)
            - max_radius
            - spacing
        )

        maximum = (
            transformed.max(axis=0)
            + max_radius
            + spacing
        )

        shape = np.ceil(
            (maximum - minimum) / spacing
        ).astype(int)

        shape = np.maximum(shape, 1)

    axes = [

        minimum[i]
        + (np.arange(shape[i]) + 0.5) * spacing

        for i in range(3)

    ]

    occupied = np.zeros(
        tuple(shape),
        dtype=bool
    )

    # 원자별 반데르발스 구를 격자로 근사
    for coord, radius in zip(
        transformed,
        atom_radii
    ):

        low = np.floor(
            (coord - radius - minimum) / spacing
        ).astype(int)

        high = np.floor(
            (coord + radius - minimum) / spacing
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

    plane_axes = [
        i for i in range(3)
        if i != axis_index
    ]

    # 모든 위치의 원래 단면 넓이
    area_all = (
        occupied.sum(
            axis=tuple(plane_axes)
        ) * spacing ** 2
    ).astype(float)

    x_all = axes[axis_index]

    nonzero = np.flatnonzero(
        area_all > 0
    )

    if len(nonzero) < 2:

        raise ValueError(
            "분석 가능한 단면 수가 부족합니다."
        )

    # 가장 처음과 마지막 점유 단면 사이의
    # 빈 단면도 유지하여 배열 인덱스를 일치시킴
    first = int(nonzero[0])

    last = int(nonzero[-1])

    slice_indices = np.arange(
        first,
        last + 1
    )

    areas = area_all[slice_indices]

    x = x_all[slice_indices]

    # 정적분 근사
    volume = float(
        np.sum(areas) * spacing
    )

    voxel_volume = float(
        occupied.sum() * spacing ** 3
    )

    # 수치 미분
    derivative = np.gradient(
        areas,
        x,
        edge_order=2 if len(areas) >= 3 else 1
    )

    # 이동평균: 원래 값의 계산에는 영향을 주지 않음
    window = 7

    padded = np.pad(
        derivative,
        (
            window // 2,
            window // 2
        ),
        mode="edge"
    )

    smooth = np.convolve(
        padded,
        np.ones(window) / window,
        mode="valid"
    )

    return {

        "occupied": occupied,

        "axes": axes,

        "area_all": area_all,

        "slice_indices": slice_indices,

        "area": areas,

        "x": x,

        "derivative": derivative,

        "smooth_derivative": smooth,

        "volume": volume,

        "voxel_volume": voxel_volume,

        "spacing": spacing,

        "voxel_count": int(
            occupied.sum()
        ),

        "axis_index": axis_index,

        "axis_name": axis_name,

        "plane_axes": plane_axes,

        "shape": shape

    }


# ============================================================
# 15. SASA 계산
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

                "표면적 (Å²)": float(
                    getattr(residue, "sasa", 0)
                )

            })

    df = pd.DataFrame(rows)

    total = (
        float(df["표면적 (Å²)"].sum())
        if not df.empty else 0.0
    )

    return total, df


# ============================================================
# 16. 전체 구조 분석
# ============================================================

def analyze_structure(
    text,
    fmt,
    direction,
    voxel_size
):

    model = parse_model(
        text,
        fmt
    )

    residue_df, ca_coords, labels, chains, scores = (
        extract_residues(model)
    )

    atom_coords, atom_radii = (
        extract_atom_data(model)
    )

    shape = calculate_sections(

        atom_coords,

        atom_radii,

        voxel_size,

        direction

    )

    sasa_total, sasa_df = calculate_sasa(
        model
    )

    return {

        "text": text,

        "format": fmt,

        "model": model,

        "residue_df": residue_df,

        "ca_coords": ca_coords,

        "labels": labels,

        "chains": chains,

        "scores": scores,

        "atom_count": len(atom_coords),

        "shape": shape,

        "sasa_total": sasa_total,

        "sasa_df": sasa_df

    }


# ============================================================
# 17. 밝은 그래프 설정
# ============================================================

def style_chart(fig, height=430):

    fig.update_layout(

        template="plotly_white",

        height=height,

        paper_bgcolor="rgba(255,255,255,0.75)",

        plot_bgcolor="rgba(248,251,255,0.95)",

        font={
            "color": "#304a65",
            "family": "Arial"
        },

        margin={
            "l": 55,
            "r": 25,
            "t": 65,
            "b": 55
        },

        xaxis={
            "gridcolor": "#e5edf5",
            "zerolinecolor": "#c8d7e6"
        },

        yaxis={
            "gridcolor": "#e5edf5",
            "zerolinecolor": "#c8d7e6"
        }

    )

    return fig


# ============================================================
# 18. 3차원 구조 그래프
# ============================================================

def make_structure_figure(
    coords,
    labels,
    chains,
    scores
):

    fig = go.Figure()

    unique_chains = list(
        dict.fromkeys(chains)
    )

    for chain_id in unique_chains:

        indices = [

            i for i, chain in enumerate(chains)

            if chain == chain_id

        ]

        xyz = coords[indices]

        chain_labels = [
            labels[i] for i in indices
        ]

        chain_scores = [
            scores[i] for i in indices
        ]

        fig.add_trace(

            go.Scatter3d(

                x=xyz[:, 0],

                y=xyz[:, 1],

                z=xyz[:, 2],

                mode="lines+markers",

                name=f"Chain {chain_id}",

                text=chain_labels,

                customdata=chain_scores,

                hovertemplate=(
                    "%{text}<br>"
                    "구조 점수: %{customdata:.1f}"
                    "<extra></extra>"
                ),

                line={
                    "color": "#79a8c7",
                    "width": 5
                },

                marker={

                    "size": 3.5,

                    "color": chain_scores,

                    "colorscale": "Viridis",

                    "cmin": 0,

                    "cmax": 100,

                    "showscale": (
                        chain_id == unique_chains[0]
                    ),

                    "colorbar": {
                        "title": "pLDDT / 점수"
                    }

                }

            )

        )

    fig.update_layout(

        title="단백질 골격(Cα 원자) 3차원 구조",

        height=620,

        paper_bgcolor="rgba(255,255,255,0.7)",

        font_color="#304a65",

        scene={

            "xaxis_title": "X (Å)",

            "yaxis_title": "Y (Å)",

            "zaxis_title": "Z (Å)",

            "aspectmode": "data",

            "bgcolor": "#f6faff"

        },

        margin={
            "l": 0,
            "r": 0,
            "t": 50,
            "b": 0
        }

    )

    return fig


# ============================================================
# 19. 앱 메인 화면
# ============================================================

st.markdown("""
<div class="hero">
    <div class="hero-tag">
        STRUCTURAL BIOINFORMATICS · CALCULUS
    </div>
    <h1>🧬 Protein 3D Math Analyzer</h1>
    <p>
        단백질의 3차원 구조를 시각화하고,
        정적분과 미분을 활용하여 입체적인 형태와 부피를 분석합니다.
    </p>
</div>
""", unsafe_allow_html=True)

# 전체 단계 안내
cols = st.columns(4)

with cols[0]:

    step_card(
        "STEP 01",
        "단백질 검색",
        "단백질 이름 및 생물 종 검색"
    )

with cols[1]:

    step_card(
        "STEP 02",
        "3차원 구조",
        "예측 구조 불러오기"
    )

with cols[2]:

    step_card(
        "STEP 03",
        "단면과 부피",
        "정적분을 이용한 부피 계산"
    )

with cols[3]:

    step_card(
        "STEP 04",
        "변화율 분석",
        "미분으로 형태 변화 관찰"
    )

st.info(
    "단백질의 구조는 AlphaFold Database에서 가져오거나 "
    "인증된 ESMFold를 이용해 예측할 수 있습니다. "
    "단일 단백질의 예측 구조와 실제 복합체 구조는 구분해야 합니다."
)


# ============================================================
# 20. 사이드바 설정
# ============================================================

st.sidebar.title("🔬 분석 설정")

direction = st.sidebar.selectbox(

    "단백질을 자르는 방향",

    [
        "가장 긴 주축",
        "X축",
        "Y축",
        "Z축"
    ],

    key="cut_direction"

)

voxel_size = st.sidebar.slider(

    "격자 한 칸의 길이 (Å)",

    0.6,

    1.8,

    1.0,

    0.1,

    key="grid_resolution"

)

st.sidebar.caption(
    "격자 간격이 작을수록 단면을 세밀하게 계산하지만 "
    "계산 시간이 길어질 수 있습니다."
)

st.sidebar.divider()

st.sidebar.markdown(
    "**데이터 출처**"
)

st.sidebar.write(
    "UniProt · AlphaFold Database"
)

st.sidebar.write(
    "구조 예측: OpenProtein ESMFold"
)


# ============================================================
# 21. 단백질 검색
# ============================================================

section_heading(
    "01",
    "단백질 검색",
    "한국어 이름, 영어 이름, 유전자명 또는 UniProt ID를 입력하세요."
)

with st.form("protein_search_form"):

    c1, c2 = st.columns([3, 2])

    with c1:

        search_term = st.text_input(

            "단백질 이름 또는 UniProt ID",

            value="keratin",

            placeholder=(
                "예: keratin, insulin, hemoglobin, P01375"
            )

        )

    with c2:

        organism_term = st.text_input(

            "생물 종 (선택사항)",

            value="",

            placeholder=(
                "예: Homo sapiens, Bos taurus, 9606"
            )

        )

    submitted = st.form_submit_button(

        "🔍 단백질 검색하기",

        type="primary",

        use_container_width=True

    )


if submitted:

    for key in [

        "protein_results",

        "selected_detail",

        "af_models",

        "loaded_structure"

    ]:

        st.session_state.pop(
            key,
            None
        )

    try:

        with st.spinner(
            "단백질 데이터베이스 검색 중..."
        ):

            taxon_id, taxon_name = resolve_taxonomy(
                organism_term
            )

            results = search_uniprot(
                search_term,
                taxon_id
            )

        st.session_state[
            "protein_results"
        ] = results

        st.session_state[
            "taxon_name"
        ] = taxon_name

        if not results:

            st.warning(
                "검색 결과가 없습니다. "
                "생물 종 입력란을 비우고 전체 종에서 검색하거나 "
                "공식 영어 이름 또는 유전자명을 입력해 보세요."
            )

    except Exception as error:

        st.error(
            f"검색 오류: {error}"
        )


# ============================================================
# 22. 검색 결과 출력
# ============================================================

results = st.session_state.get(
    "protein_results",
    []
)

if results:

    section_heading(
        "02",
        "검색 결과 및 단백질 선택",
        "분석할 단백질을 선택하세요."
    )

    st.caption(
        f"검색 결과 {len(results)}개 · "
        f"생물 종: {st.session_state.get('taxon_name', '전체')}"
    )

    results_df = pd.DataFrame([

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

        results_df,

        use_container_width=True,

        hide_index=True,

        key="protein_results_table"

    )

    choices = [

        (
            f"{p['name']} | "
            f"{p['accession']} | "
            f"{p['organism']}"
        )

        for p in results

    ]

    chosen = st.selectbox(

        "분석할 단백질 선택",

        choices,

        key="chosen_protein"

    )

    selected_summary = results[
        choices.index(chosen)
    ]

    try:

        detail = get_uniprot_entry(
            selected_summary["accession"]
        )

        st.session_state[
            "selected_detail"
        ] = detail

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "UniProt ID",
            detail["accession"]
        )

        c2.metric(
            "아미노산 수",
            f"{detail['length']:,}개"
        )

        c3.metric(
            "생물 종",
            detail["organism"]
        )

        with st.expander(
            "아미노산 서열 및 생물학적 기능"
        ):

            st.write("아미노산 서열")

            st.code(
                detail["sequence"]
            )

            st.write("생물학적 기능")

            st.write(
                detail["function"]
            )

    except Exception as error:

        st.error(
            f"단백질 정보 조회 실패: {error}"
        )

    if st.button(

        "다음 단계: AlphaFold 구조 조회",

        type="primary",

        key="lookup_alphafold"

    ):

        try:

            with st.spinner(
                "예측 구조 검색 중..."
            ):

                models = get_alphafold_models(
                    detail["accession"]
                )

            st.session_state[
                "af_models"
            ] = models

            if not models:

                st.warning(
                    "기존 AlphaFold 구조가 없습니다. "
                    "아래의 새로운 구조 예측 기능을 사용할 수 있습니다."
                )

        except Exception as error:

            st.error(
                f"AlphaFold 검색 오류: {error}"
            )


# ============================================================
# 23. 기존 AlphaFold 모델
# ============================================================

models = st.session_state.get(
    "af_models",
    []
)

detail = st.session_state.get(
    "selected_detail"
)

if models and detail:

    section_heading(
        "03",
        "기존 3차원 구조 선택",
        "AlphaFold Database에 저장된 예측 모델을 불러옵니다."
    )

    model_names = [

        (
            f"{item['model_id']} · "
            f"버전 {item['version'] or '?'}"
        )

        for item in models

    ]

    chosen_model = st.selectbox(
        "예측 모델",
        model_names,
        key="af_model_choice"
    )

    selected_model = models[
        model_names.index(chosen_model)
    ]

    if st.button(

        "기존 3차원 구조 불러오기",

        type="primary",

        key="load_existing_structure"

    ):

        try:

            with st.spinner(
                "구조 파일 다운로드 및 분석 중..."
            ):

                text, fmt, url = download_structure(

                    selected_model["pdb_url"],

                    selected_model["cif_url"]

                )

                analysis = analyze_structure(

                    text,

                    fmt,

                    direction,

                    voxel_size

                )

            analysis["source"] = "AlphaFold Database"

            analysis["protein"] = detail

            analysis["url"] = url

            st.session_state[
                "loaded_structure"
            ] = analysis

            st.success(
                "3차원 구조 분석이 완료되었습니다."
            )

        except Exception as error:

            st.error(
                f"구조 분석 실패: {error}"
            )


# ============================================================
# 24. 새로운 구조 예측
# ============================================================

if detail:

    section_heading(
        "04",
        "새로운 단백질 구조 예측",
        "AlphaFold Database에 구조가 없는 경우 ESMFold를 사용할 수 있습니다."
    )

    username, password = (
        get_openprotein_credentials()
    )

    if not username or not password:

        st.warning(
            "OpenProtein 계정 인증 정보가 설정되지 않았습니다. "
            "기존 AlphaFold 구조 검색 기능은 계속 이용할 수 있습니다."
        )

    else:

        st.success(
            "OpenProtein 계정 인증 정보가 확인되었습니다."
        )

    if st.button(

        "ESMFold로 새 구조 예측하기",

        type="primary",

        disabled=not bool(username and password),

        key="predict_structure"

    ):

        try:

            with st.spinner(
                "ESMFold가 새로운 3차원 구조를 예측하고 있습니다..."
            ):

                cif_text = predict_new_structure(
                    detail["sequence"]
                )

                analysis = analyze_structure(

                    cif_text,

                    "cif",

                    direction,

                    voxel_size

                )

            analysis["source"] = "ESMFold"

            analysis["protein"] = detail

            analysis["url"] = "OpenProtein.AI"

            st.session_state[
                "loaded_structure"
            ] = analysis

            st.success(
                "새 구조 예측 및 수학적 분석 완료"
            )

        except Exception as error:

            st.error(
                f"ESMFold 예측 실패: {error}"
            )


# ============================================================
# 25. 분석 결과
# ============================================================

loaded = st.session_state.get(
    "loaded_structure"
)

if loaded:

    shape = loaded["shape"]

    protein = loaded["protein"]

    st.divider()

    section_heading(
        "05",
        "단백질 분석 결과",
        "아래 탭에서 구조, 단면, 부피와 변화율을 확인하세요."
    )

    st.markdown(
        f"""
        <div class="step-card">
            <div class="step-number">ANALYZED PROTEIN</div>
            <div class="step-title">
                {protein['name']}
            </div>
            <div class="step-desc">
                {protein['organism']} ·
                UniProt ID: {protein['accession']} ·
                구조 출처: {loaded['source']}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "아미노산 잔기",
        f"{len(loaded['residue_df']):,}개"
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
        "전체 표면적(SASA)",
        f"{loaded['sasa_total']:,.1f} Å²"
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([

        "① 3차원 구조",

        "② 단면 넓이와 부피",

        "③ 미분과 변화율",

        "④ 표면적과 신뢰도",

        "⑤ 계산 원리와 활용"

    ])


    # ========================================================
    # TAB 1. 3D 구조
    # ========================================================

    with tab1:

        section_heading(
            "01",
            "단백질의 3차원 입체 구조",
            "아미노산의 중심 원자를 연결한 단백질 골격입니다."
        )

        fig3d = make_structure_figure(

            loaded["ca_coords"],

            loaded["labels"],

            loaded["chains"],

            loaded["scores"]

        )

        st.plotly_chart(

            fig3d,

            use_container_width=True,

            key="protein_3d_plot"

        )

        st.info(
            "각 점은 아미노산의 Cα 원자를 나타내며, "
            "점들을 연결해 단백질의 전체적인 접힘 형태를 보여줍니다. "
            "전체 원자의 표면이나 단백질의 실제 표면을 표현한 그림은 아닙니다."
        )

        extension = (
            "cif"
            if loaded["format"] == "cif"
            else "pdb"
        )

        st.download_button(

            "3차원 구조 파일 다운로드",

            data=loaded["text"],

            file_name=(
                f"{protein['accession']}_structure.{extension}"
            ),

            mime="text/plain",

            key="download_structure"

        )


    # ========================================================
    # TAB 2. 단면 넓이 및 부피
    # ========================================================

    with tab2:

        section_heading(
            "02",
            "단면 넓이와 전체 부피 분석",
            "단백질을 얇은 단면으로 나누어 각 단면의 넓이를 계산합니다."
        )

        st.markdown("### 단면 넓이란?")

        st.write(
            "단백질을 특정 방향으로 자르면 위치에 따라 "
            "잘린 면의 넓이가 달라집니다. "
            "이를 위치에 따른 단면 넓이로 나타냅니다."
        )

        st.latex(
            r"A_i=N_i(\Delta x)^2"
        )

        st.caption(
            "Nᵢ: 해당 단면에 들어 있는 단백질 격자 칸의 수. "
            "Δx: 격자 한 칸의 길이."
        )

        area_fig = go.Figure()

        area_fig.add_trace(

            go.Scatter(

                x=shape["x"],

                y=shape["area"],

                mode="lines",

                line={
                    "color": "#3198b9",
                    "width": 3
                },

                fill="tozeroy",

                fillcolor="rgba(70,170,200,0.15)",

                name="단면 넓이"

            )

        )

        style_chart(
            area_fig
        )

        area_fig.update_layout(
            title="위치에 따른 단면 넓이"
        )

        area_fig.update_xaxes(
            title="단면 위치 (Å)"
        )

        area_fig.update_yaxes(
            title="단면 넓이 (Å²)"
        )

        st.plotly_chart(

            area_fig,

            use_container_width=True,

            key="area_graph"

        )

        st.caption(
            "그래프가 높을수록 해당 위치에서 단백질이 차지하는 "
            "단면의 넓이가 크다는 의미입니다."
        )

        st.markdown("### 정적분으로 부피 계산하기")

        st.write(
            "각 단면의 넓이를 얇은 두께만큼 곱하여 누적하면 "
            "단백질의 전체 부피를 근사할 수 있습니다."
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
            "격자 간격",
            f"{shape['spacing']:.2f} Å"
        )

        st.info(
            "이 부피는 실제 단백질의 원자를 반데르발스 구로 근사한 뒤 "
            "격자로 나누어 계산한 값입니다."
        )

        st.markdown("### 원하는 위치의 단면 직접 확인")

        selected_position = st.slider(

            "단면 위치 선택",

            min_value=0,

            max_value=len(shape["slice_indices"]) - 1,

            value=len(shape["slice_indices"]) // 2,

            key="selected_slice"

        )

        # 원래 격자의 인덱스와 저장된 단면 배열의 인덱스를 분리
        original_index = int(
            shape["slice_indices"][selected_position]
        )

        selected_area = float(
            shape["area"][selected_position]
        )

        selected_x = float(
            shape["x"][selected_position]
        )

        slice_data = np.take(

            shape["occupied"],

            original_index,

            axis=shape["axis_index"]

        )

        p0, p1 = shape["plane_axes"]

        slice_fig = go.Figure(

            data=go.Heatmap(

                z=slice_data.T.astype(int),

                x=shape["axes"][p0],

                y=shape["axes"][p1],

                colorscale=[
                    [0, "#eff5fb"],
                    [1, "#3198b9"]
                ],

                showscale=False

            )

        )

        style_chart(
            slice_fig,
            450
        )

        slice_fig.update_layout(
            title=f"{selected_x:.2f} Å 위치의 실제 단면"
        )

        st.plotly_chart(

            slice_fig,

            use_container_width=True,

            key="cross_section_image"

        )

        c1, c2 = st.columns(2)

        c1.metric(
            "선택한 단면 넓이",
            f"{selected_area:.2f} Å²"
        )

        c2.metric(
            "선택한 위치",
            f"{selected_x:.2f} Å"
        )

        st.caption(
            "파란색 영역은 단백질이 차지하는 공간을 격자로 표현한 것입니다."
        )

        section_df = pd.DataFrame({

            "위치 (Å)": shape["x"],

            "단면 넓이 (Å²)": shape["area"]

        })

        st.download_button(

            "단면 계산 데이터 CSV 저장",

            section_df.to_csv(
                index=False,
                encoding="utf-8-sig"
            ),

            file_name="protein_cross_sections.csv",

            key="download_sections"

        )


    # ========================================================
    # TAB 3. 미분과 변화율
    # ========================================================

    with tab3:

        section_heading(
            "03",
            "미분을 이용한 단면 넓이 변화율",
            "단백질의 위치에 따라 단면 넓이가 얼마나 빠르게 변하는지 분석합니다."
        )

        st.markdown("### 미분은 무엇을 계산할까?")

        st.write(
            "단백질을 자르는 위치를 x, 해당 위치의 넓이를 A(x)라고 하면 "
            "미분은 위치가 변할 때 단면 넓이가 얼마나 빠르게 "
            "증가하거나 감소하는지 나타냅니다."
        )

        st.latex(
            r"A'(x)=\frac{dA(x)}{dx}"
        )

        st.markdown("### 실제 프로그램의 계산 방법")

        st.write(
            "단면 넓이는 일정한 간격으로 계산된 데이터이므로 "
            "중앙 차분을 이용해 미분값을 근사합니다."
        )

        st.latex(
            r"A'(x_i)\approx"
            r"\frac{A(x_{i+1})-A(x_{i-1})}{2\Delta x}"
        )

        st.markdown("### 단면 넓이의 변화율 그래프")

        st.write(
            "이 그래프는 단백질의 진동이나 주파수를 나타내지 않습니다. "
            "단면을 이동하면서 넓이가 얼마나 빠르게 달라지는지를 나타냅니다."
        )

        show_raw = st.checkbox(
            "원래 계산값(격자 오차가 포함된 변화율)도 함께 표시하기",
            value=False,
            key="show_raw_derivative"
        )

        derivative_fig = go.Figure()

        if show_raw:

            derivative_fig.add_trace(

                go.Scatter(

                    x=shape["x"],

                    y=shape["derivative"],

                    mode="lines",

                    line={
                        "color": "#aab9c8",
                        "width": 1
                    },

                    name="원래 수치 미분값"

                )

            )

        derivative_fig.add_trace(

            go.Scatter(

                x=shape["x"],

                y=shape["smooth_derivative"],

                mode="lines",

                line={
                    "color": "#8d75c6",
                    "width": 3
                },

                name="이동평균으로 본 변화 경향"

            )

        )

        derivative_fig.add_hline(

            y=0,

            line_dash="dash",

            line_color="#9aaaba"

        )

        style_chart(
            derivative_fig,
            450
        )

        derivative_fig.update_layout(
            title="위치에 따른 단면 넓이 변화율"
        )

        derivative_fig.update_xaxes(
            title="단백질을 자르는 위치 (Å)"
        )

        derivative_fig.update_yaxes(
            title="단면 넓이 변화율 (Å)"
        )

        st.plotly_chart(

            derivative_fig,

            use_container_width=True,

            key="derivative_graph"

        )

        st.markdown("### 그래프 읽는 방법")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.markdown(
                "**양수 (+)**"
            )

            st.success(
                "다음 위치로 갈수록 단면 넓이가 증가하는 방향"
            )

        with col2:

            st.markdown(
                "**음수 (-)**"
            )

            st.warning(
                "다음 위치로 갈수록 단면 넓이가 감소하는 방향"
            )

        with col3:

            st.markdown(
                "**0에 가까움**"
            )

            st.info(
                "단면 넓이의 변화가 작거나 거의 일정한 구간"
            )

        st.divider()

        st.markdown("### 변화율 계산 결과")

        max_idx = int(
            np.argmax(shape["smooth_derivative"])
        )

        min_idx = int(
            np.argmin(shape["smooth_derivative"])
        )

        c1, c2 = st.columns(2)

        c1.metric(

            "가장 빠르게 넓어지는 위치",

            f"{shape['x'][max_idx]:.2f} Å",

            f"{shape['smooth_derivative'][max_idx]:.2f} Å"

        )

        c2.metric(

            "가장 빠르게 좁아지는 위치",

            f"{shape['x'][min_idx]:.2f} Å",

            f"{shape['smooth_derivative'][min_idx]:.2f} Å"

        )

        st.caption(
            "이 위치는 이동평균된 수치 미분값을 기준으로 찾은 결과입니다. "
            "격자 간격과 분석 방향에 따라 달라질 수 있습니다."
        )

        derivative_df = pd.DataFrame({

            "위치 (Å)": shape["x"],

            "단면 넓이 (Å²)": shape["area"],

            "원래 변화율 (Å)": shape["derivative"],

            "이동평균 변화율 (Å)": shape["smooth_derivative"]

        })

        st.dataframe(

            derivative_df,

            use_container_width=True,

            hide_index=True,

            key="derivative_table"

        )

        st.download_button(

            "미분 분석 데이터 CSV 저장",

            derivative_df.to_csv(
                index=False,
                encoding="utf-8-sig"
            ),

            file_name="protein_derivative.csv",

            key="download_derivative"

        )


    # ========================================================
    # TAB 4. 표면적 및 구조 신뢰도
    # ========================================================

    with tab4:

        section_heading(
            "04",
            "표면적과 구조 예측 신뢰도",
            "단백질의 표면 노출 정도와 AI 예측 점수를 확인합니다."
        )

        st.markdown("### SASA란?")

        st.write(
            "SASA는 단백질 표면 중 물과 같은 용매가 접근할 수 있는 "
            "면적입니다. 단백질의 바깥쪽으로 노출된 부분을 "
            "수치로 나타낸 것입니다."
        )

        st.metric(
            "전체 SASA",
            f"{loaded['sasa_total']:,.2f} Å²"
        )

        if not loaded["sasa_df"].empty:

            sasa_fig = px.line(

                loaded["sasa_df"],

                x="잔기 번호",

                y="표면적 (Å²)",

                color="체인",

                title="아미노산 위치별 표면적"

            )

            style_chart(
                sasa_fig
            )

            st.plotly_chart(

                sasa_fig,

                use_container_width=True,

                key="sasa_graph"

            )

        st.info(
            "SASA는 단백질 표면의 노출 정도를 설명하는 보조 지표입니다. "
            "단면 넓이나 부피와는 다른 개념입니다."
        )

        st.divider()

        st.markdown("### pLDDT란?")

        st.write(
            "pLDDT는 AI가 예측한 각 아미노산 위치의 구조에 대한 "
            "국소 신뢰도를 나타내는 점수입니다."
        )

        confidence = loaded["residue_df"]

        plddt_fig = px.line(

            confidence,

            x="순번",

            y="구조 점수(B-factor)",

            hover_data=["표시 이름"],

            title="아미노산 위치별 구조 점수"

        )

        plddt_fig.update_yaxes(
            range=[0, 100]
        )

        style_chart(
            plddt_fig
        )

        st.plotly_chart(

            plddt_fig,

            use_container_width=True,

            key="plddt_graph"

        )

        st.caption(
            "AlphaFold와 ESMFold 예측 파일의 B-factor 필드에 "
            "기록된 구조 점수를 표시합니다. 구조 점수가 높다고 "
            "해당 단백질의 기능이 더 좋다는 의미는 아닙니다."
        )


    # ========================================================
    # TAB 5. 계산 방법과 활용
    # ========================================================

    with tab5:

        section_heading(
            "05",
            "수학적 계산 과정과 생명과학적 활용",
            "프로그램이 실제로 수행하는 계산의 원리를 확인합니다."
        )

        st.markdown("### ① 3차원 공간을 수학적으로 표현")

        st.write(
            "단백질을 구성하는 각 원자의 중심 좌표와 반지름을 이용합니다. "
            "원자 하나가 차지하는 공간은 구의 방정식으로 나타낼 수 있습니다."
        )

        st.latex(
            r"(x-x_i)^2+(y-y_i)^2+(z-z_i)^2\leq r_i^2"
        )

        st.write(
            "이 조건을 만족하는 작은 격자를 단백질이 차지하는 "
            "공간으로 분류합니다."
        )

        st.divider()

        st.markdown("### ② 단면 넓이 계산")

        st.latex(
            r"A_i=N_i(\Delta x)^2"
        )

        st.write(
            "해당 단면에서 단백질이 차지하는 격자 칸의 개수에 "
            "격자 한 칸의 넓이를 곱합니다."
        )

        st.divider()

        st.markdown("### ③ 정적분으로 전체 부피 계산")

        st.latex(
            r"V=\int_a^b A(x)\,dx"
        )

        st.latex(
            r"V\approx\sum_{i=1}^{n}A_i\Delta x"
        )

        st.write(
            "각 단면의 넓이를 얇은 두께만큼 곱하여 누적하는 "
            "리만 합의 원리를 이용합니다."
        )

        st.divider()

        st.markdown("### ④ 미분으로 형태 변화 분석")

        st.latex(
            r"A'(x)=\frac{dA(x)}{dx}"
        )

        st.latex(
            r"A'(x_i)\approx"
            r"\frac{A(x_{i+1})-A(x_{i-1})}{2\Delta x}"
        )

        st.write(
            "인접한 위치에서의 단면 넓이를 비교해 "
            "단면 넓이의 변화율을 근사합니다."
        )

        st.divider()

        st.markdown("### ⑤ 미적분의 기본정리")

        st.latex(
            r"V(x)=\int_a^x A(t)\,dt"
        )

        st.latex(
            r"V'(x)=A(x)"
        )

        st.write(
            "특정 위치까지 누적된 부피를 미분하면 "
            "그 위치의 단면 넓이가 됩니다."
        )

        st.divider()

        st.markdown("### ⑥ 실제 생명과학 연구에서의 활용")

        st.write(
            "단백질의 입체적인 형태와 부피를 수치화하면 "
            "서로 다른 단백질이나 변이 단백질의 구조적 차이를 "
            "비교하는 기초 자료로 활용할 수 있습니다."
        )

        st.write(
            "예를 들어 케라틴의 단일 사슬 구조를 분석하면 "
            "모발을 구성하는 케라틴의 입체적 형태를 이해할 수 있으며, "
            "TNF-α를 분석하면 항체 바이오의약품이 표적으로 삼는 "
            "단백질의 구조적 특징을 이해하는 데 도움이 됩니다."
        )

        st.write(
            "이러한 분석은 구조생물학, 구조 생물정보학 및 "
            "바이오의약품의 단백질 특성 평가와 연결됩니다."
        )

        st.warning(
            "단백질 하나의 부피나 단면 넓이만으로 "
            "실제 기능, 강도, 안정성 또는 항체 결합 효과를 "
            "확정할 수는 없습니다."
        )


# ============================================================
# 26. 마무리
# ============================================================

st.divider()

st.markdown("""
<div class="hero">
    <div class="hero-tag">
        RESEARCH SUMMARY
    </div>
    <h1>단백질의 입체적 형태를 미적분으로 해석하다</h1>
    <p>
        원자들의 공간좌표를 바탕으로 단백질의 형태를 수치화하고,
        정적분으로 부피를 근사하며,
        미분으로 위치에 따른 형태 변화를 분석합니다.
    </p>
</div>
""", unsafe_allow_html=True)

st.caption(
    "Protein 3D Math Analyzer | "
    "UniProt · AlphaFold Database · OpenProtein ESMFold · "
    "Biopython · NumPy · Plotly"
)
