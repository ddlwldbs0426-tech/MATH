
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

# 원자별 반데르발스 반지름 (Å)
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

st.markdown("""
<style>
.main-title {
    font-size: 2.15rem;
    font-weight: 800;
}
.subtitle {
    color: #64748b;
    font-size: 1rem;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 2. 자주 사용하는 단백질 사전
# ============================================================

# UniProt accession을 직접 연결해 검색 정확도 향상

HAIR_KERATINS = [

    ("Q15323", "KRT31",
     "Keratin, type I cuticular Ha1",
     "제1형 모발 케라틴"),

    ("Q14532", "KRT32",
     "Keratin, type I cuticular Ha2",
     "제1형 모발 케라틴"),

    ("Q14525", "KRT33B",
     "Keratin, type I cuticular Ha3-II",
     "제1형 모발 케라틴"),

    ("O76011", "KRT34",
     "Keratin, type I cuticular Ha4",
     "제1형 모발 케라틴"),

    ("Q14533", "KRT81",
     "Keratin, type II cuticular Hb1",
     "제2형 모발 케라틴"),

    ("O43790", "KRT86",
     "Keratin, type II cuticular Hb6",
     "제2형 모발 케라틴"),

]

EPITHELIAL_KERATINS = [

    ("P04264", "KRT1",
     "Keratin, type II cytoskeletal 1",
     "상피 케라틴"),

    ("P02533", "KRT14",
     "Keratin, type I cytoskeletal 14",
     "상피 케라틴"),

    ("P13647", "KRT5",
     "Keratin, type II cytoskeletal 5",
     "상피 케라틴"),

]

KERATIN_ALL = (
    HAIR_KERATINS + EPITHELIAL_KERATINS
)

SPECIAL_ACCESSIONS = {

    "KRT31": "Q15323",
    "Q15323": "Q15323",

    "KRT32": "Q14532",
    "Q14532": "Q14532",

    "KRT33B": "Q14525",
    "Q14525": "Q14525",

    "KRT34": "O76011",
    "O76011": "O76011",

    "KRT81": "Q14533",
    "Q14533": "Q14533",

    "KRT86": "O43790",
    "O43790": "O43790",

    "KRT1": "P04264",
    "P04264": "P04264",

    "KRT14": "P02533",
    "P02533": "P02533",

    "KRT5": "P13647",
    "P13647": "P13647",

    "P01375": "P01375",
    "TNF": "P01375",

}

KOREAN_ALIASES = {

    "인슐린": "insulin",
    "헤모글로빈": "hemoglobin",
    "콜라겐": "collagen",
    "액틴": "actin",
    "미오신": "myosin",
    "튜불린": "tubulin",
    "종양괴사인자": "TNF-alpha",
    "종양괴사인자알파": "TNF-alpha",
    "티엔에프알파": "TNF-alpha",

}


def normalize_text(text):

    text = str(text).strip().lower()

    text = text.replace("α", "alpha")

    text = re.sub(r"[\s_\-]+", "", text)

    return text


# ============================================================
# 3. UniProt 정보 파싱
# ============================================================

def parse_uniprot_entry(entry, category="일반 단백질"):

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
        gene for gene in genes if gene
    ]

    organism = entry.get(
        "organism", {}
    )

    sequence = entry.get(
        "sequence", {}
    )

    function = "등록된 기능 설명이 없습니다."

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

        "accession": entry.get(
            "primaryAccession", ""
        ),

        "name": (
            name
            or entry.get("uniProtkbId", "이름 미상")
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

        "category": category,

    }


# ============================================================
# 4. UniProt 개별 항목 조회
# ============================================================

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_uniprot_entry(accession, category="일반 단백질"):

    response = requests.get(

        f"{UNIPROT_ENTRY}/{accession}.json",

        headers={
            "Accept": "application/json"
        },

        timeout=30

    )

    response.raise_for_status()

    return parse_uniprot_entry(
        response.json(),
        category
    )


# ============================================================
# 5. UniProt 검색 API
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def search_uniprot_api(
    term,
    organism_id
):

    headers = {
        "Accept": "application/json",
        "User-Agent": "Protein3DMathAnalyzer/1.0"
    }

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

    safe_term = term.replace('"', "")

    queries = [

        f'protein_name:"{safe_term}"',

        f"gene:{safe_term}",

        safe_term

    ]

    found = {}

    for query_part in queries:

        query = f"({query_part})"

        if organism_id:

            query += (
                f" AND organism_id:{organism_id}"
            )

        params = {

            "query": query,

            "format": "json",

            "size": 30,

            "fields": (
                "accession,id,protein_name,"
                "gene_names,organism_name,"
                "length,sequence"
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

                parsed = parse_uniprot_entry(
                    entry
                )

                if parsed["accession"]:

                    found[
                        parsed["accession"]
                    ] = parsed

            if found:
                break

        except (
            requests.RequestException,
            ValueError
        ):

            continue

    return list(found.values())


# ============================================================
# 6. 케라틴 및 한국어 검색 보정
# ============================================================

def search_protein(term, organism_id):

    key = normalize_text(term)

    # 한국어 단백질명 변환
    term = KOREAN_ALIASES.get(
        key,
        term
    )

    key = normalize_text(term)

    # 특정 단백질의 ID가 입력된 경우
    if key.upper() in SPECIAL_ACCESSIONS:

        accession = SPECIAL_ACCESSIONS[
            key.upper()
        ]

        return [
            fetch_uniprot_entry(accession)
        ]

    # 사람의 모발 케라틴 검색
    hair_terms = {

        "모발케라틴",
        "머리카락케라틴",
        "hairkeratin",
        "hairkeratins"

    }

    epithelial_terms = {

        "상피케라틴",
        "피부케라틴",
        "epithelialkeratin"

    }

    generic_keratin_terms = {

        "케라틴",
        "keratin",
        "keratins"

    }

    if key in hair_terms:

        if organism_id not in (None, "9606"):

            return search_uniprot_api(
                "keratin",
                organism_id
            )

        records = []

        for acc, gene, name, category in HAIR_KERATINS:

            try:

                item = fetch_uniprot_entry(
                    acc,
                    category
                )

                records.append(item)

            except requests.RequestException:

                continue

        return records

    if key in epithelial_terms:

        if organism_id not in (None, "9606"):

            return search_uniprot_api(
                "keratin",
                organism_id
            )

        records = []

        for acc, gene, name, category in EPITHELIAL_KERATINS:

            try:

                records.append(
                    fetch_uniprot_entry(
                        acc,
                        category
                    )
                )

            except requests.RequestException:

                continue

        return records

    if key in generic_keratin_terms:

        if organism_id not in (None, "9606"):

            return search_uniprot_api(
                "keratin",
                organism_id
            )

        records = []

        for acc, gene, name, category in KERATIN_ALL:

            try:

                records.append(
                    fetch_uniprot_entry(
                        acc,
                        category
                    )
                )

            except requests.RequestException:

                continue

        return records

    # 일반 단백질은 실제 API 검색
    return search_uniprot_api(
        term,
        organism_id
    )


# ============================================================
# 7. AlphaFold API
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

            "pdb_url": item.get("pdbUrl"),

            "cif_url": item.get("cifUrl"),

        })

    return models


# ============================================================
# 8. AlphaFold 구조 파일 다운로드
# ============================================================

@st.cache_data(ttl=86400, show_spinner=False)
def download_structure(pdb_url, cif_url):

    options = [

        (cif_url, "cif"),

        (pdb_url, "pdb")

    ]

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

        except requests.RequestException:

            continue

    raise RuntimeError(
        "AlphaFold 구조 파일을 가져오지 못했습니다."
    )


# ============================================================
# 9. 구조 파일 읽기
# ============================================================

def parse_model(text, fmt):

    if fmt == "cif":

        parser = MMCIFParser(
            QUIET=True,
            auth_chains=True,
            auth_residues=True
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
            "구조 파일에서 모델을 찾을 수 없습니다."
        )

    return models[0]


# ============================================================
# 10. 단백질 원자 좌표와 반지름 추출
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
            "단백질 원자 좌표를 찾지 못했습니다."
        )

    return (
        np.asarray(coordinates),
        np.asarray(radii)
    )


# ============================================================
# 11. 아미노산 및 pLDDT 데이터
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

            position = residue.id[1]

            label = (
                f"{chain.id}:{aa}{position}"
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

                "잔기 번호": position,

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
# 12. PCA 방향 설정
# ============================================================

def transform_coordinates(
    coordinates,
    direction
):

    center = coordinates.mean(axis=0)

    centered = coordinates - center

    if direction == "PCA 주축":

        _, _, vt = np.linalg.svd(
            centered,
            full_matrices=False
        )

        basis = vt

        axis_index = 0

        axis_name = "주성분 제1축"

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
        basis,
        center,
        axis_index,
        axis_name
    )


# ============================================================
# 13. 3차원 격자 생성 및 단면 넓이 계산
# ============================================================

def calculate_voxel_sections(
    atom_coords,
    atom_radii,
    voxel_size,
    direction,
    max_voxels=500000
):

    transformed, basis, center, axis_index, axis_name = (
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

    shape = np.maximum(
        shape,
        1
    )

    # 메모리 제한에 맞게 간격 자동 조정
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

        shape = np.maximum(
            shape,
            1
        )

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

    # 원자별 반데르발스 구를 voxel에 표시
    for coord, radius in zip(
        transformed,
        atom_radii
    ):

        low = np.floor(
            (
                coord - radius - mins
            ) / spacing
        ).astype(int)

        high = np.floor(
            (
                coord + radius - mins
            ) / spacing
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

        # 여러 원자가 겹치는 공간은 한 번만 계산
        occupied[sx, sy, sz] |= inside

    plane_axes = [
        i for i in range(3)
        if i != axis_index
    ]

    # 한 단면의 넓이 = 점유 voxel 수 × voxel 넓이
    full_areas = (
        occupied.sum(
            axis=tuple(plane_axes)
        ) * spacing ** 2
    ).astype(float)

    positions = axes[axis_index]

    nonzero = np.where(
        full_areas > 0
    )[0]

    if len(nonzero) == 0:

        raise ValueError(
            "단백질이 차지하는 공간을 계산하지 못했습니다."
        )

    first = int(nonzero[0])

    last = int(nonzero[-1])

    areas = full_areas[
        first:last + 1
    ]

    x = positions[
        first:last + 1
    ]

    if len(areas) < 2:

        raise ValueError(
            "단면이 너무 적어 부피와 변화율을 계산할 수 없습니다."
        )

    # 정적분: 중점 리만 합 근사
    volume_integral = float(
        np.sum(areas) * spacing
    )

    # voxel 점유 부피와 교차 확인
    volume_voxel = float(
        occupied.sum() * spacing ** 3
    )

    # 미분: 수치 미분
    derivative = np.gradient(
        areas,
        x,
        edge_order=2 if len(areas) >= 3 else 1
    )

    # 넓이의 극대·극소 후보 찾기
    local_maxima = []
    local_minima = []

    for i in range(1, len(derivative)):

        if (
            derivative[i - 1] > 0
            and derivative[i] <= 0
        ):

            local_maxima.append(i)

        elif (
            derivative[i - 1] < 0
            and derivative[i] >= 0
        ):

            local_minima.append(i)

    return {

        "occupied": occupied,

        "axes": axes,

        "area": areas,

        "x": x,

        "derivative": derivative,

        "volume": volume_integral,

        "voxel_volume": volume_voxel,

        "spacing": spacing,

        "voxel_count": int(
            occupied.sum()
        ),

        "axis_index": axis_index,

        "axis_name": axis_name,

        "plane_axes": plane_axes,

        "first": first,

        "last": last,

        "maxima": local_maxima,

        "minima": local_minima,

        "shape": shape,

    }


# ============================================================
# 14. SASA 분석
# ============================================================

def calculate_sasa(model):

    protein_model = copy.deepcopy(model)

    for chain in list(protein_model):

        for residue in list(chain):

            if not is_aa(
                residue,
                standard=False
            ):

                chain.detach_child(
                    residue.id
                )

    ShrakeRupley(
        n_points=100
    ).compute(
        protein_model,
        level="R"
    )

    rows = []

    for chain in protein_model:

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

    total = float(
        df["SASA (Å²)"].sum()
    ) if not df.empty else 0.0

    return total, df


# ============================================================
# 15. 3차원 구조 시각화
# ============================================================

def make_structure_plot(
    coordinates,
    labels,
    confidence
):

    fig = go.Figure()

    fig.add_trace(

        go.Scatter3d(

            x=coordinates[:, 0],

            y=coordinates[:, 1],

            z=coordinates[:, 2],

            mode="lines+markers",

            text=labels,

            customdata=confidence,

            hovertemplate=(
                "%{text}<br>"
                "pLDDT: %{customdata:.1f}"
                "<extra></extra>"
            ),

            line={
                "color": "#94A3B8",
                "width": 4
            },

            marker={

                "size": 3,

                "color": confidence,

                "colorscale": "RdYlGn",

                "cmin": 0,

                "cmax": 100,

                "colorbar": {
                    "title": "pLDDT"
                }

            }

        )

    )

    fig.update_layout(

        title="단백질 3차원 구조 (Cα 원자)",

        height=620,

        scene={

            "xaxis_title": "X (Å)",

            "yaxis_title": "Y (Å)",

            "zaxis_title": "Z (Å)",

            "aspectmode": "data"

        }

    )

    return fig


# ============================================================
# 16. 단백질별 기능과 연구 활용 설명
# ============================================================

def get_biological_interpretation(protein):

    accession = protein["accession"]

    gene = protein["gene"].upper()

    if accession == "Q15323":

        return {

            "title": "KRT31 · 제1형 모발 케라틴",

            "function": (
                "모발에 존재하는 제1형 케라틴입니다. "
                "제2형 모발 케라틴과 함께 케라틴 중간섬유를 "
                "형성하는 구조적 구성 요소입니다."
            ),

            "application": (
                "단면 넓이와 부피를 통해 모발 케라틴 사슬의 "
                "입체적 형태를 정량화할 수 있습니다. "
                "제2형 케라틴과의 결합 구조까지 분석하면 "
                "모발 섬유 조립의 구조적 특징을 탐색할 수 있습니다."
            ),

            "limitation": (
                "KRT31 단독 구조는 실제 모발 섬유 전체가 아닙니다. "
                "모발의 강도와 탄성을 직접 계산할 수 없습니다."
            )

        }

    if accession == "O43790":

        return {

            "title": "KRT86 · 제2형 모발 케라틴",

            "function": (
                "모발 줄기의 케라틴 중간섬유를 구성하는 "
                "제2형 케라틴입니다. 제1형 모발 케라틴과 "
                "이종이량체를 형성합니다."
            ),

            "application": (
                "제2형 케라틴 사슬의 공간적 형태와 부피를 "
                "분석하고 제1형 케라틴과의 구조적 관계를 "
                "탐색하는 기초 자료로 활용할 수 있습니다."
            ),

            "limitation": (
                "단일 KRT86 구조만으로 모발 전체의 기계적 강도나 "
                "탄성을 판단할 수 없습니다."
            )

        }

    if "KRT" in gene:

        return {

            "title": "케라틴 계열 단백질",

            "function": (
                "케라틴은 세포의 중간섬유를 구성하는 "
                "구조 단백질 계열입니다."
            ),

            "application": (
                "케라틴의 입체적 형태와 부피, 표면적을 "
                "정량화하여 구조적 특징을 비교할 수 있습니다."
            ),

            "limitation": (
                "케라틴 종류와 존재 조직에 따라 기능이 다르며, "
                "단일 단백질의 형태만으로 조직의 물리적 특성을 "
                "확정할 수 없습니다."
            )

        }

    if accession == "P01375":

        return {

            "title": "TNF-alpha · 종양괴사인자",

            "function": (
                "면역 및 염증 반응에 관여하는 사이토카인입니다."
            ),

            "application": (
                "항체가 표적으로 삼는 항원의 입체적 형태와 "
                "표면 특성을 분석할 수 있습니다. "
                "항원-항체 복합체 구조를 추가로 확보하면 "
                "접촉 부위의 공간적 특성도 연구할 수 있습니다."
            ),

            "limitation": (
                "단량체 구조만으로 TNF-alpha의 생리적 삼량체나 "
                "항체 결합 구조를 설명할 수 없습니다."
            )

        }

    return {

        "title": protein["name"],

        "function": protein["function"],

        "application": (
            "단백질의 입체적 형태, 부피, 단면 넓이 및 "
            "표면적을 정량화하여 구조와 기능 사이의 "
            "관계를 연구하는 기초 자료로 활용할 수 있습니다."
        ),

        "limitation": (
            "기하학적 분석 결과만으로 단백질의 생물학적 기능이나 "
            "물리적 특성을 확정할 수 없습니다."
        )

    }


# ============================================================
# 17. 앱 타이틀
# ============================================================

st.markdown(
    '<div class="main-title">'
    '🧬 Protein 3D Math Analyzer'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    '단백질 3차원 구조의 시각화 및 미적분학적 분석'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "UniProt과 AlphaFold Database의 공개 데이터를 이용하여 "
    "단백질 구조를 가져오고 수학적으로 분석합니다. "
    "새로운 서열의 구조를 직접 예측하는 기능은 아닙니다."
)


# ============================================================
# 18. 검색 화면
# ============================================================

with st.form("search_form"):

    c1, c2 = st.columns([3, 2])

    with c1:

        search_term = st.text_input(

            "단백질 이름 또는 UniProt ID",

            value="케라틴",

            placeholder=(
                "예: 케라틴, keratin, 모발 케라틴, P01375"
            )

        )

    with c2:

        organism = st.selectbox(

            "생물 종",

            list(ORGANISMS.keys()),

            index=0

        )

    search_button = st.form_submit_button(

        "🔎 단백질 검색",

        type="primary",

        use_container_width=True

    )


if search_button:

    for key in [

        "search_results",

        "af_models",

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

                ORGANISMS[organism]

            )

        st.session_state[
            "search_results"
        ] = results

        if not results:

            st.warning(
                "검색 결과가 없습니다. "
                "단백질의 유전자명이나 UniProt ID를 "
                "입력해 보세요."
            )

    except Exception as error:

        st.error(str(error))


# ============================================================
# 19. 검색 결과 표시
# ============================================================

results = st.session_state.get(
    "search_results",
    []
)

if results:

    st.divider()

    st.subheader(
        "1. 단백질 검색 결과"
    )

    if normalize_text(search_term) in {

        "케라틴",
        "keratin",
        "keratins"

    }:

        st.info(
            "케라틴은 여러 종류의 단백질을 포함하는 단백질군입니다. "
            "머리카락을 분석하려면 제1형 KRT31 또는 "
            "제2형 KRT86을 선택하는 것을 추천합니다."
        )

    result_df = pd.DataFrame([

        {

            "단백질 이름": item["name"],

            "유전자": item["gene"],

            "UniProt ID": item["accession"],

            "생물 종": item["organism"],

            "아미노산 수": item["length"],

            "분류": item["category"]

        }

        for item in results

    ])

    st.dataframe(

        result_df,

        use_container_width=True,

        hide_index=True,

        key="search_result_table"

    )

    options = [

        (
            f"{item['name']} | "
            f"{item['accession']} | "
            f"{item['gene']}"
        )

        for item in results

    ]

    selected_label = st.selectbox(

        "분석할 단백질을 선택하세요",

        options,

        key="selected_protein"

    )

    selected = results[
        options.index(selected_label)
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "UniProt ID",
        selected["accession"]
    )

    c2.metric(
        "아미노산 수",
        f"{selected['length']:,}개"
    )

    c3.metric(
        "생물 종",
        selected["organism"]
    )

    with st.expander(
        "아미노산 서열 확인"
    ):

        st.code(
            selected["sequence"]
            or "서열 정보 없음"
        )

    with st.expander(
        "단백질의 생물학적 기능"
    ):

        st.write(
            selected["function"]
        )

    if st.button(

        "2. AlphaFold 예측 구조 조회",

        type="primary",

        key="alphafold_search"

    ):

        try:

            with st.spinner(
                "AlphaFold Database API 조회 중..."
            ):

                models = get_alphafold_models(
                    selected["accession"]
                )

            st.session_state[
                "af_models"
            ] = models

            st.session_state[
                "af_selected_protein"
            ] = selected

            st.session_state.pop(
                "loaded_protein",
                None
            )

            if not models:

                st.warning(
                    "해당 단백질에 연결된 AlphaFold 모델을 "
                    "찾지 못했습니다."
                )

        except Exception as error:

            st.error(
                f"AlphaFold API 오류: {error}"
            )


# ============================================================
# 20. AlphaFold 모델 선택
# ============================================================

models = st.session_state.get(
    "af_models",
    []
)

if models:

    st.divider()

    st.subheader(
        "2. AlphaFold 구조 모델"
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

        "예측 구조 선택",

        model_labels,

        key="selected_model"

    )

    selected_model = models[
        model_labels.index(
            selected_model_label
        )
    ]

    metric = selected_model["global_metric"]

    if metric is not None:

        st.metric(
            "전체 구조 신뢰도 관련 지표",
            f"{metric:.2f}"
        )

    st.caption(
        "AlphaFold의 신뢰도 지표는 구조 예측의 품질과 관련된 값이며, "
        "실제 실험 결과나 단백질 기능의 확실성을 의미하지 않습니다."
    )

    st.divider()

    st.subheader(
        "3. 수학적 분석 설정"
    )

    c1, c2 = st.columns(2)

    with c1:

        direction = st.selectbox(

            "단백질 절단 방향",

            [
                "PCA 주축",
                "X축",
                "Y축",
                "Z축"
            ],

            key="axis_direction"

        )

    with c2:

        voxel_size = st.slider(

            "격자 한 칸의 길이 (Å)",

            0.6,

            1.8,

            1.0,

            0.1,

            key="voxel_resolution"

        )

    st.caption(
        "격자 간격이 작을수록 더 세밀하게 근사할 수 있지만 "
        "계산량이 증가합니다."
    )

    if st.button(

        "4. 3차원 구조 불러오기 및 수학적 분석",

        type="primary",

        key="run_structure_analysis"

    ):

        try:

            with st.spinner(
                "구조 다운로드 및 수학적 계산 중..."
            ):

                structure_text, fmt, source = (
                    download_structure(

                        selected_model["pdb_url"],

                        selected_model["cif_url"]

                    )
                )

                model = parse_model(
                    structure_text,
                    fmt
                )

                residue_df, ca_coords, labels, confidence = (
                    extract_residues(model)
                )

                atom_coords, atom_radii = (
                    extract_atom_data(model)
                )

                shape = calculate_voxel_sections(

                    atom_coords,

                    atom_radii,

                    voxel_size,

                    direction

                )

                sasa_total, sasa_table = (
                    calculate_sasa(model)
                )

            st.session_state[
                "loaded_protein"
            ] = {

                "protein": st.session_state[
                    "af_selected_protein"
                ],

                "model": selected_model,

                "structure_text": structure_text,

                "format": fmt,

                "source": source,

                "residue_df": residue_df,

                "ca_coords": ca_coords,

                "labels": labels,

                "confidence": confidence,

                "atom_count": len(atom_coords),

                "shape": shape,

                "sasa_total": sasa_total,

                "sasa_table": sasa_table

            }

            st.success(
                "구조 분석이 완료되었습니다."
            )

        except Exception as error:

            st.error(
                f"구조 분석 오류: {error}"
            )


# ============================================================
# 21. 분석 결과 화면
# ============================================================

loaded = st.session_state.get(
    "loaded_protein"
)

if loaded:

    protein = loaded["protein"]

    shape = loaded["shape"]

    residue_df = loaded["residue_df"]

    interpretation = get_biological_interpretation(
        protein
    )

    st.divider()

    st.header(
        "4. 단백질 구조 분석 결과"
    )

    st.write(
        f"**{protein['name']}** · "
        f"UniProt ID: **{protein['accession']}**"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "아미노산",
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
        "전체 SASA",
        f"{loaded['sasa_total']:,.1f} Å²"
    )

    tabs = st.tabs([

        "① 3차원 구조",

        "② 단면 넓이와 부피",

        "③ 미분과 형태 변화",

        "④ 표면적과 신뢰도",

        "⑤ 수학 계산 과정 및 활용"

    ])


    # ========================================================
    # TAB 1. 3차원 구조
    # ========================================================

    with tabs[0]:

        st.subheader(
            "단백질 3차원 구조"
        )

        st.write(
            "각 점은 단백질의 Cα 원자를 나타내며 "
            "색은 해당 위치의 pLDDT 값을 나타냅니다."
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

                marker={

                    "size": 3,

                    "color": loaded["confidence"],

                    "colorscale": "RdYlGn",

                    "cmin": 0,

                    "cmax": 100,

                    "colorbar": {
                        "title": "pLDDT"
                    }

                },

                line={
                    "color": "#94A3B8",
                    "width": 4
                }

            )

        )

        fig.update_layout(

            title="AlphaFold 예측 구조",

            height=650,

            scene={

                "xaxis_title": "X (Å)",

                "yaxis_title": "Y (Å)",

                "zaxis_title": "Z (Å)",

                "aspectmode": "data"

            }

        )

        st.plotly_chart(

            fig,

            use_container_width=True,

            key="protein_3d_visualization"

        )

        st.download_button(

            "3차원 구조 파일 다운로드",

            data=loaded["structure_text"],

            file_name=(
                f"{protein['accession']}_structure."
                f"{loaded['format']}"
            ),

            mime="text/plain",

            key="download_structure"

        )


    # ========================================================
    # TAB 2. 정적분과 부피 분석
    # ========================================================

    with tabs[1]:

        st.subheader(
            "정적분을 이용한 단백질 부피 분석"
        )

        st.write(
            "단백질의 3차원 구조를 일정한 간격의 단면으로 나누고 "
            "각 위치에서 단백질이 차지하는 단면 넓이를 계산합니다."
        )

        st.latex(
            r"A_i=N_i(\Delta x)^2"
        )

        st.write(
            "Nᵢ는 i번째 단면에서 단백질이 차지하는 "
            "격자 칸의 개수입니다."
        )

        st.latex(
            r"V=\int_a^b A(x)\,dx"
        )

        st.write(
            "각 단면의 넓이를 얇은 두께만큼 곱해 누적하면 "
            "단백질이 차지하는 전체 부피를 근사할 수 있습니다."
        )

        st.latex(
            r"V\approx\sum_{i=1}^{n} A_i\Delta x"
        )

        area_fig = go.Figure()

        area_fig.add_trace(

            go.Scatter(

                x=shape["x"],

                y=shape["area"],

                mode="lines",

                fill="tozeroy",

                name="단면 넓이"

            )

        )

        area_fig.update_layout(

            title=(
                f"{shape['axis_name']} 방향의 위치별 단면 넓이"
            ),

            xaxis_title="단면 위치 (Å)",

            yaxis_title="단면 넓이 (Å²)",

            height=440

        )

        st.plotly_chart(

            area_fig,

            use_container_width=True,

            key="section_area_graph"

        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "분석 단면 수",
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

        st.caption(
            f"분석 방향: {shape['axis_name']} / "
            f"격자 크기: {tuple(shape['shape'])}"
        )

        st.markdown(
            "### 실제 3차원 단면 확인"
        )

        selected_index = st.slider(

            "잘라 볼 단면 번호",

            min_value=shape["first"],

            max_value=shape["last"],

            value=(
                shape["first"] + shape["last"]
            ) // 2,

            key="section_index"

        )

        slice_data = np.take(

            shape["occupied"],

            selected_index,

            axis=shape["axis_index"]

        )

        p0, p1 = shape["plane_axes"]

        slice_fig = go.Figure(

            data=go.Heatmap(

                z=slice_data.T.astype(int),

                x=shape["axes"][p0],

                y=shape["axes"][p1],

                colorscale=[

                    [0, "#F1F5F9"],

                    [1, "#2563EB"]

                ],

                showscale=False

            )

        )

        slice_fig.update_layout(

            title=(
                f"선택 위치의 단면 구조 "
                f"(격자 점유 영역 표시)"
            ),

            xaxis_title="단면 좌표 (Å)",

            yaxis_title="단면 좌표 (Å)",

            height=450

        )

        st.plotly_chart(

            slice_fig,

            use_container_width=True,

            key="single_section_graph"

        )

        current_area = float(
            shape["area_all"][selected_index]
        )

        st.metric(
            "선택한 단면 넓이",
            f"{current_area:.2f} Å²"
        )

        section_df = pd.DataFrame({

            "위치 (Å)": shape["x"],

            "단면 넓이 (Å²)": shape["area"]

        })

        st.dataframe(

            section_df,

            use_container_width=True,

            hide_index=True,

            key="section_values_table"

        )

        st.download_button(

            "단면 계산 결과 CSV 저장",

            section_df.to_csv(
                index=False,
                encoding="utf-8-sig"
            ),

            file_name="cross_section_results.csv",

            key="download_section_data"

        )

        st.info(
            "부피는 반데르발스 구의 합집합을 격자로 근사한 값입니다. "
            "격자 간격이 달라지면 계산 결과도 달라질 수 있습니다."
        )


    # ========================================================
    # TAB 3. 미분과 단면 변화
    # ========================================================

    with tabs[2]:

        st.subheader(
            "미분을 이용한 단면 넓이 변화 분석"
        )

        st.write(
            "각 위치의 단면 넓이가 다음 위치로 이동할 때 "
            "얼마나 빠르게 변화하는지 계산합니다."
        )

        st.latex(
            r"A'(x)=\frac{dA(x)}{dx}"
        )

        st.write(
            "컴퓨터에서는 연속적인 미분 대신 "
            "이웃한 단면 넓이의 차이를 이용한 수치 미분을 수행합니다."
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

                name="단면 넓이 변화율"

            )

        )

        derivative_fig.add_hline(
            y=0,
            line_dash="dash"
        )

        derivative_fig.update_layout(

            title="위치별 단면 넓이 변화율",

            xaxis_title="위치 x (Å)",

            yaxis_title="변화율 (Å)",

            height=440

        )

        st.plotly_chart(

            derivative_fig,

            use_container_width=True,

            key="section_derivative_graph"

        )

        max_idx = int(
            np.argmax(shape["derivative"])
        )

        min_idx = int(
            np.argmin(shape["derivative"])
        )

        c1, c2 = st.columns(2)

        c1.metric(

            "가장 빠르게 넓어지는 위치",

            f"{shape['x'][max_idx]:.2f} Å",

            f"{shape['derivative'][max_idx]:.2f} Å"

        )

        c2.metric(

            "가장 빠르게 좁아지는 위치",

            f"{shape['x'][min_idx]:.2f} Å",

            f"{shape['derivative'][min_idx]:.2f} Å"

        )

        st.markdown(
            "### 단면 넓이의 극값 후보"
        )

        if shape["maxima"]:

            st.write(
                "극대 후보 위치:"
            )

            st.write([

                round(
                    float(shape["x"][i]),
                    2
                )

                for i in shape["maxima"]

            ])

        if shape["minima"]:

            st.write(
                "극소 후보 위치:"
            )

            st.write([

                round(
                    float(shape["x"][i]),
                    2
                )

                for i in shape["minima"]

            ])

        st.caption(
            "극대·극소는 수치 미분값의 부호 변화로 찾은 후보입니다. "
            "격자 해상도에 따라 위치가 달라질 수 있습니다."
        )

        derivative_df = pd.DataFrame({

            "위치 (Å)": shape["x"],

            "단면 넓이 (Å²)": shape["area"],

            "변화율 (Å)": shape["derivative"]

        })

        st.dataframe(

            derivative_df,

            use_container_width=True,

            hide_index=True,

            key="derivative_data_table"

        )

        st.download_button(

            "미분 계산 결과 CSV 저장",

            derivative_df.to_csv(
                index=False,
                encoding="utf-8-sig"
            ),

            file_name="section_derivative.csv",

            key="download_derivative_data"

        )


    # ========================================================
    # TAB 4. SASA와 pLDDT
    # ========================================================

    with tabs[3]:

        st.subheader(
            "보조 분석: 표면적과 구조 예측 신뢰도"
        )

        st.write(
            "SASA는 용매에 노출된 단백질 표면의 넓이를 의미하며, "
            "pLDDT는 AI가 예측한 각 아미노산 주변 구조의 신뢰도입니다."
        )

        st.metric(
            "전체 SASA",
            f"{loaded['sasa_total']:,.2f} Å²"
        )

        if not loaded["sasa_table"].empty:

            sasa_fig = px.line(

                loaded["sasa_table"],

                x="잔기 번호",

                y="SASA (Å²)",

                color="체인",

                title="아미노산 잔기별 표면적"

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

        plddt_fig = px.line(

            residue_df,

            x="순번",

            y="pLDDT",

            hover_data=["잔기"],

            title="위치별 구조 예측 신뢰도"

        )

        plddt_fig.update_yaxes(
            range=[0, 100]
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
            "pLDDT는 예측된 구조의 국소 신뢰도를 나타내며 "
            "단백질의 기능이나 실제 구조의 실험적 정확도를 "
            "직접 보증하지 않습니다."
        )


    # ========================================================
    # TAB 5. 수학 계산 과정 및 활용
    # ========================================================

    with tabs[4]:

        st.subheader(
            "수학적 계산 과정과 연구 활용"
        )

        st.markdown(
            "## ① 공간좌표를 이용한 단백질 형태 표현"
        )

        st.write(
            "PDB 또는 mmCIF 구조 파일에는 각 원자의 "
            "3차원 좌표와 원자 종류가 기록되어 있습니다. "
            "본 프로그램은 이 좌표를 이용해 원자 주변을 "
            "반데르발스 구로 표현합니다."
        )

        st.latex(
            r"(x-x_i)^2+(y-y_i)^2+(z-z_i)^2\leq r_i^2"
        )

        st.write(
            "위 식은 원자 i를 중심으로 반지름 rᵢ인 구 안에 "
            "공간상의 한 점이 포함되는지를 판단하는 조건입니다. "
            "여러 원자의 구가 차지하는 공간을 합쳐 "
            "단백질의 입체적인 형태를 근사합니다."
        )

        st.divider()

        st.markdown(
            "## ② 정적분을 이용한 부피 계산"
        )

        st.write(
            "단백질을 일정한 간격으로 잘라 각 단면이 "
            "차지하는 격자의 수를 계산합니다."
        )

        st.latex(
            r"A_i=N_i(\Delta x)^2"
        )

        st.write(
            "Nᵢ는 해당 단면의 점유 격자 수이며, "
            "Δx는 한 격자의 길이입니다."
        )

        st.latex(
            r"V\approx\sum_{i=1}^{n}A_i\Delta x"
        )

        st.write(
            "각 단면의 넓이에 얇은 두께를 곱하여 더하면 "
            "전체 부피를 구할 수 있습니다. "
            "이는 정적분을 직사각형의 합으로 근사하는 "
            "리만 합의 원리입니다."
        )

        st.write(
            f"현재 분석 결과: 약 **{shape['volume']:,.2f} Å³**"
        )

        st.divider()

        st.markdown(
            "## ③ 미분을 이용한 형태 변화 분석"
        )

        st.write(
            "단백질의 단면 넓이를 위치 x에 대한 함수 A(x)로 "
            "정의하면, 도함수는 위치에 따른 넓이의 변화율을 나타냅니다."
        )

        st.latex(
            r"A'(x)=\frac{dA(x)}{dx}"
        )

        st.latex(
            r"A'(x_i)\approx"
            r"\frac{A(x_{i+1})-A(x_{i-1})}{2\Delta x}"
        )

        st.write(
            "실제 좌표 데이터는 연속함수가 아니라 일정한 간격의 "
            "격자 데이터이므로 중앙 차분을 사용합니다. "
            "도함수가 양수인 구간에서는 단면 넓이가 증가하고, "
            "음수인 구간에서는 감소합니다."
        )

        st.divider()

        st.markdown(
            "## ④ 적분과 미분의 관계"
        )

        st.write(
            "위치 x까지 누적된 부피를 V(x)라고 하면 "
            "정적분으로 다음과 같이 나타낼 수 있습니다."
        )

        st.latex(
            r"V(x)=\int_a^x A(t)\,dt"
        )

        st.write(
            "미적분의 기본정리에 따라 이를 미분하면 "
            "해당 위치의 단면 넓이가 됩니다."
        )

        st.latex(
            r"V'(x)=A(x)"
        )

        st.divider()

        st.markdown(
            "## ⑤ 이 분석은 어디에 활용할 수 있을까?"
        )

        st.markdown(
            f"### {interpretation['title']}"
        )

        st.write(
            "**단백질의 생물학적 기능**"
        )

        st.write(
            interpretation["function"]
        )

        st.write(
            "**형태 분석의 활용 가능성**"
        )

        st.write(
            interpretation["application"]
        )

        st.warning(
            "해석 시 주의사항: "
            + interpretation["limitation"]
        )

        st.markdown(
            "### 일반적인 연구 활용"
        )

        st.write(
            "첫째, 서로 다른 단백질이나 변이 단백질의 "
            "부피와 단면 넓이를 비교하여 구조적 차이를 "
            "정량적으로 파악할 수 있습니다."
        )

        st.write(
            "둘째, 특정 위치의 단면이 급격하게 좁아지거나 "
            "넓어지는 현상을 확인하여 입체 구조의 특징을 "
            "분석할 수 있습니다."
        )

        st.write(
            "셋째, 단백질의 표면적과 노출 부위를 분석하여 "
            "항체나 다른 분자가 상호작용할 수 있는 "
            "구조적 영역을 연구하는 기초 자료로 활용할 수 있습니다."
        )

        st.write(
            "단, 단백질의 단면 넓이와 부피만으로 "
            "생물학적 기능, 기계적 강도, 항체 결합 친화도를 "
            "확정할 수는 없습니다. 실제 기능과 연결하려면 "
            "단백질의 조립 상태, 상호작용 및 실험 자료가 필요합니다."
        )


# ============================================================
# 22. 앱 마무리
# ============================================================

st.divider()

st.subheader(
    "연구상 한계"
)

st.write(
    "본 앱은 AlphaFold Database에 저장된 단백질의 "
    "기존 예측 구조를 가져오는 프로그램이며, "
    "새로운 아미노산 서열의 3차원 구조를 직접 예측하지 않습니다."
)

st.write(
    "부피 계산은 원자의 반데르발스 구를 voxel 격자로 "
    "근사하는 방식입니다. 격자 간격이 작아질수록 "
    "공간을 세밀하게 표현할 수 있지만 계산 결과에는 "
    "격자 근사 오차가 남습니다."
)

st.write(
    "케라틴처럼 여러 단백질이 결합하여 섬유 구조를 "
    "형성하는 경우, 단일 단백질의 예측 구조만으로 "
    "전체 섬유의 형태와 물리적 특성을 설명할 수 없습니다."
)

st.caption(
    "Protein 3D Math Analyzer | "
    "UniProt API · AlphaFold Database · Python · Streamlit"
)
