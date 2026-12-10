
import copy
import io
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from Bio.Align import PairwiseAligner
from Bio.PDB import PDBParser, ShrakeRupley
from Bio.PDB.Polypeptide import is_aa
from scipy.spatial import cKDTree


# =========================================================
# 1. 앱 기본 설정
# =========================================================

st.set_page_config(
    page_title="Virtual Antibody Design & Evaluation",
    page_icon="🧬",
    layout="wide",
)

REFERENCE_ID = "4G3Y"
REFERENCE_ANTIGEN = "C"
REFERENCE_HEAVY = "H"
REFERENCE_LIGHT = "L"

AA_MAP = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D",
    "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}

VALID_AA = set("ACDEFGHIKLMNPQRSTVWYX")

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


# =========================================================
# 2. 기준 PDB 다운로드 및 구조 읽기
# =========================================================

@st.cache_data(ttl=86400)
def download_reference_pdb():

    url = f"https://files.rcsb.org/download/{REFERENCE_ID}.pdb"

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    if "ATOM" not in response.text:
        raise ValueError("PDB 파일에서 원자 좌표를 찾을 수 없습니다.")

    return response.text


def parse_structure(pdb_text):

    parser = PDBParser(QUIET=True)

    structure = parser.get_structure(
        "protein_complex",
        io.StringIO(pdb_text)
    )

    models = list(structure.get_models())

    if not models:
        raise ValueError("PDB 파일에서 구조 모델을 찾을 수 없습니다.")

    return models[0]


def get_chain_ids(model):

    return [chain.id for chain in model]


# =========================================================
# 3. 아미노산 서열 처리 및 비교
# =========================================================

def clean_sequence(sequence):

    sequence = re.sub(
        r"\s+",
        "",
        str(sequence).upper()
    )

    invalid = set(sequence) - VALID_AA

    if invalid:
        raise ValueError(
            "올바르지 않은 아미노산 1문자 코드가 포함되어 있습니다: "
            + ", ".join(sorted(invalid))
        )

    return sequence


def extract_sequence(chain):

    letters = []

    for residue in chain:

        if is_aa(residue, standard=False):

            letters.append(
                AA_MAP.get(residue.resname.upper(), "X")
            )

    return "".join(letters)


def compare_sequences(input_sequence, structure_sequence):

    seq1 = clean_sequence(input_sequence)
    seq2 = clean_sequence(structure_sequence)

    if not seq1 or not seq2:
        return None

    aligner = PairwiseAligner()

    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -4
    aligner.extend_gap_score = -0.5

    alignment = aligner.align(seq1, seq2)[0]

    paired_positions = [
        (i, j)
        for i, j in zip(
            alignment.indices[0],
            alignment.indices[1]
        )
        if i >= 0 and j >= 0
    ]

    if not paired_positions:
        return None

    matches = sum(
        seq1[i] == seq2[j]
        for i, j in paired_positions
    )

    identity = matches / len(paired_positions) * 100

    coverage = (
        len(paired_positions)
        / min(len(seq1), len(seq2))
        * 100
    )

    return identity, coverage


# =========================================================
# 4. 원자 좌표 추출
# =========================================================

def extract_atoms(chain):

    coordinates = []
    metadata = []

    for residue in chain:

        if not is_aa(residue, standard=False):
            continue

        for atom in residue:

            element = (
                atom.element or ""
            ).strip().upper()

            if element in {"H", "D"}:
                continue

            coordinates.append(
                atom.coord.astype(float)
            )

            insertion_code = residue.id[2].strip()

            residue_label = (
                f"{chain.id}:{residue.resname}"
                f"{residue.id[1]}{insertion_code}"
            )

            metadata.append({
                "residue": residue_label,
                "atom": atom.name
            })

    if not coordinates:

        return np.empty((0, 3), dtype=float), []

    return np.asarray(coordinates, dtype=float), metadata


# =========================================================
# 5. 원자 간 거리 및 접촉 아미노산 계산
# =========================================================

def calculate_contacts(
    model,
    antigen_id,
    antibody_ids,
    cutoff
):

    antigen_coords, antigen_meta = extract_atoms(
        model[antigen_id]
    )

    antibody_coords = []
    antibody_meta = []

    for chain_id in antibody_ids:

        coords, meta = extract_atoms(
            model[chain_id]
        )

        if len(coords):
            antibody_coords.extend(coords)
            antibody_meta.extend(meta)

    antibody_coords = np.asarray(
        antibody_coords,
        dtype=float
    )

    if len(antigen_coords) == 0:
        raise ValueError("항원 체인에서 분석할 원자를 찾지 못했습니다.")

    if len(antibody_coords) == 0:
        raise ValueError("항체 체인에서 분석할 원자를 찾지 못했습니다.")

    antigen_tree = cKDTree(antigen_coords)
    antibody_tree = cKDTree(antibody_coords)

    neighbors = antigen_tree.query_ball_tree(
        antibody_tree,
        r=float(cutoff)
    )

    residue_pairs = {}

    atom_pair_count = 0
    minimum_distance = float("inf")

    for i, neighbor_indices in enumerate(neighbors):

        for j in neighbor_indices:

            distance = float(
                np.linalg.norm(
                    antigen_coords[i] - antibody_coords[j]
                )
            )

            atom_pair_count += 1

            minimum_distance = min(
                minimum_distance,
                distance
            )

            pair_key = (
                antigen_meta[i]["residue"],
                antibody_meta[j]["residue"]
            )

            if pair_key not in residue_pairs:

                residue_pairs[pair_key] = {
                    "최소 거리(Å)": distance,
                    "접촉 원자쌍 수": 1
                }

            else:

                residue_pairs[pair_key]["최소 거리(Å)"] = min(
                    residue_pairs[pair_key]["최소 거리(Å)"],
                    distance
                )

                residue_pairs[pair_key]["접촉 원자쌍 수"] += 1

    rows = [
        {
            "TNF-α 아미노산": pair[0],
            "항체 아미노산": pair[1],
            "최소 거리(Å)": values["최소 거리(Å)"],
            "접촉 원자쌍 수": values["접촉 원자쌍 수"]
        }
        for pair, values in residue_pairs.items()
    ]

    columns = [
        "TNF-α 아미노산",
        "항체 아미노산",
        "최소 거리(Å)",
        "접촉 원자쌍 수"
    ]

    contacts_df = pd.DataFrame(
        rows,
        columns=columns
    )

    if not contacts_df.empty:

        contacts_df = contacts_df.sort_values(
            "최소 거리(Å)"
        ).reset_index(drop=True)

        median_distance = float(
            contacts_df["최소 거리(Å)"].median()
        )

        minimum_value = minimum_distance

    else:

        median_distance = None
        minimum_value = None

    return {
        "contacts": contacts_df,
        "atom_pairs": atom_pair_count,
        "min_distance": minimum_value,
        "median_distance": median_distance
    }


# =========================================================
# 6. 용매 접근 가능 표면적(SASA) 계산
# =========================================================

def calculate_sasa(
    original_model,
    selected_chains,
    n_points=100
):

    model = copy.deepcopy(original_model)

    for chain in list(model):

        if chain.id not in selected_chains:

            model.detach_child(chain.id)
            continue

        for residue in list(chain):

            if not is_aa(residue, standard=False):

                chain.detach_child(residue.id)
                continue

            for atom in list(residue):

                element = (
                    atom.element or ""
                ).strip().upper()

                if element in {"H", "D"}:

                    residue.detach_child(atom.id)

    if not list(model.get_atoms()):
        raise ValueError("SASA를 계산할 원자가 없습니다.")

    calculator = ShrakeRupley(
        n_points=int(n_points)
    )

    calculator.compute(
        model,
        level="A"
    )

    return float(
        sum(float(atom.sasa) for atom in model.get_atoms())
    )


# =========================================================
# 7. 복합체 전체 분석
# =========================================================

@st.cache_data(show_spinner=False)
def analyze_complex(
    pdb_text,
    antigen_id,
    antibody_ids,
    cutoff,
    surface_points
):

    model = parse_structure(pdb_text)

    available_chains = get_chain_ids(model)

    selected_chains = (
        [antigen_id] + list(antibody_ids)
    )

    for chain_id in selected_chains:

        if chain_id not in available_chains:

            raise ValueError(
                f"PDB 구조에 체인 {chain_id}이(가) 없습니다."
            )

    if antigen_id in antibody_ids:

        raise ValueError(
            "항원 체인과 항체 체인은 서로 달라야 합니다."
        )

    distance_result = calculate_contacts(
        model,
        antigen_id,
        antibody_ids,
        cutoff
    )

    antigen_sasa = calculate_sasa(
        model,
        [antigen_id],
        surface_points
    )

    antibody_sasa = calculate_sasa(
        model,
        antibody_ids,
        surface_points
    )

    complex_sasa = calculate_sasa(
        model,
        selected_chains,
        surface_points
    )

    bsa = (
        antigen_sasa
        + antibody_sasa
        - complex_sasa
    )

    interface_area = bsa / 2

    sequences = {
        chain_id: extract_sequence(model[chain_id])
        for chain_id in selected_chains
    }

    return {
        **distance_result,
        "antigen_sasa": antigen_sasa,
        "antibody_sasa": antibody_sasa,
        "complex_sasa": complex_sasa,
        "bsa": bsa,
        "interface_area": interface_area,
        "sequences": sequences,
        "cutoff": float(cutoff),
        "surface_points": int(surface_points)
    }


# =========================================================
# 8. 3차원 구조 시각화
# =========================================================

def make_3d_figure(
    pdb_text,
    chain_colors,
    figure_title
):

    model = parse_structure(pdb_text)

    fig = go.Figure()

    for chain_id, color in chain_colors.items():

        if chain_id not in model:
            continue

        x_values = []
        y_values = []
        z_values = []
        labels = []

        for residue in model[chain_id]:

            if not is_aa(residue, standard=False):
                continue

            if "CA" not in residue:
                continue

            coord = residue["CA"].coord

            x_values.append(float(coord[0]))
            y_values.append(float(coord[1]))
            z_values.append(float(coord[2]))

            labels.append(
                f"{residue.resname} {residue.id[1]}"
            )

        fig.add_trace(
            go.Scatter3d(
                x=x_values,
                y=y_values,
                z=z_values,
                mode="lines+markers",
                name=f"Chain {chain_id}",
                text=labels,
                hovertemplate=(
                    f"Chain {chain_id}<br>%{{text}}<extra></extra>"
                ),
                line={
                    "color": color,
                    "width": 5
                },
                marker={
                    "size": 2,
                    "color": color
                }
            )
        )

    fig.update_layout(
        title=figure_title,
        height=520,
        scene={
            "xaxis_title": "X (Å)",
            "yaxis_title": "Y (Å)",
            "zaxis_title": "Z (Å)",
            "aspectmode": "data"
        },
        margin={
            "l": 0,
            "r": 0,
            "b": 0,
            "t": 50
        }
    )

    return fig


# =========================================================
# 9. 공통 분석 결과 출력
# =========================================================

def display_result(result, key_prefix):

    contacts_df = result["contacts"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "접촉 원자쌍",
        f"{result['atom_pairs']:,}개"
    )

    col2.metric(
        "접촉 아미노산 쌍",
        f"{len(contacts_df):,}쌍"
    )

    col3.metric(
        "결합 계면 면적",
        f"{result['interface_area']:.1f} Å²"
    )

    minimum = result["min_distance"]

    col4.metric(
        "최소 원자 간 거리",
        f"{minimum:.2f} Å" if minimum is not None else "없음"
    )

    st.markdown("### 접촉 아미노산 목록")

    if contacts_df.empty:

        st.warning(
            "설정한 거리 범위에서 접촉하는 아미노산 쌍이 없습니다."
        )

    else:

        st.dataframe(
            contacts_df.head(100),
            use_container_width=True,
            hide_index=True,
            key=f"{key_prefix}_contacts_table"
        )

        histogram = px.histogram(
            contacts_df,
            x="최소 거리(Å)",
            nbins=20,
            title="접촉 아미노산 쌍의 최소 거리 분포",
            labels={
                "최소 거리(Å)": "최소 거리 (Å)"
            }
        )

        st.plotly_chart(
            histogram,
            use_container_width=True,
            key=f"{key_prefix}_distance_histogram"
        )

        st.download_button(
            label="접촉 아미노산 데이터 CSV 저장",
            data=contacts_df.to_csv(
                index=False,
                encoding="utf-8-sig"
            ),
            file_name=f"{key_prefix}_contacts.csv",
            mime="text/csv",
            key=f"{key_prefix}_contacts_download"
        )

    st.markdown("### 표면적 분석")

    area_df = pd.DataFrame({
        "분석 대상": [
            "TNF-α 단독",
            "항체 단독",
            "결합 복합체"
        ],
        "SASA (Å²)": [
            result["antigen_sasa"],
            result["antibody_sasa"],
            result["complex_sasa"]
        ]
    })

    st.dataframe(
        area_df,
        use_container_width=True,
        hide_index=True,
        key=f"{key_prefix}_sasa_table"
    )

    st.info(
        f"가려진 전체 표면적(BSA): "
        f"{result['bsa']:.2f} Å²\n\n"
        f"계면 한쪽 기준 면적: "
        f"{result['interface_area']:.2f} Å²"
    )

    st.caption(
        "SASA는 원자 표면의 용매 접근 가능 부분을 수치적으로 근사한 값입니다."
    )


# =========================================================
# 10. 체인 선택 검증
# =========================================================

def validate_chain_selection(
    antigen_id,
    heavy_id,
    light_id
):

    if len({antigen_id, heavy_id, light_id}) != 3:

        raise ValueError(
            "TNF-α, 중쇄, 경쇄에는 서로 다른 체인을 지정해야 합니다."
        )


# =========================================================
# 11. 메인 화면 및 사이드바
# =========================================================

st.markdown(
    '<div class="main-title">'
    '🧬 Virtual Antibody Design & Evaluation'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'TNF-α 항체 후보의 구조적 특성을 수학적으로 분석하는 프로그램'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("---")

st.sidebar.title("⚙️ 분석 설정")

cutoff = st.sidebar.slider(
    "접촉 판정 거리 (Å)",
    2.0,
    10.0,
    5.0,
    0.5,
    key="global_cutoff"
)

surface_points = st.sidebar.slider(
    "표면 계산 점 개수",
    50,
    300,
    100,
    50,
    key="global_surface_points"
)

st.sidebar.caption(
    "표면 계산 점이 많을수록 표면적 근사가 세밀해질 수 있지만 "
    "계산 시간이 늘어납니다."
)

st.sidebar.markdown("---")

st.sidebar.write("**기준 항체: Infliximab**")
st.sidebar.write("**기준 PDB: 4G3Y**")
st.sidebar.write("TNF-α: Chain C")
st.sidebar.write("중쇄: Chain H")
st.sidebar.write("경쇄: Chain L")


# =========================================================
# 12. 기준 항체 분석
# =========================================================

try:

    with st.spinner(
        "기준 항체의 구조를 분석하고 있습니다..."
    ):

        reference_text = download_reference_pdb()

        reference_result = analyze_complex(
            reference_text,
            REFERENCE_ANTIGEN,
            [
                REFERENCE_HEAVY,
                REFERENCE_LIGHT
            ],
            cutoff,
            surface_points
        )

except Exception as error:

    st.error(
        f"기준 항체 분석 오류: {error}"
    )

    st.stop()


# =========================================================
# 13. 탭 구성
# =========================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "① 기준 항체 분석",
    "② 가상 항체 후보 등록",
    "③ 구조 비교 평가",
    "④ 수학적 분석"
])


# =========================================================
# TAB 1. 기준 항체 분석
# =========================================================

with tab1:

    st.subheader("기준 항체: Infliximab")

    st.write(
        "실제 TNF-α와 인플릭시맙 Fab의 결합 구조를 기준 데이터로 사용합니다."
    )

    st.markdown(
        "[RCSB PDB 4G3Y 구조 확인]"
        "(https://www.rcsb.org/structure/4G3Y)"
    )

    chain_df = pd.DataFrame({
        "체인": ["H", "L", "C"],
        "구성": [
            "항체 중쇄",
            "항체 경쇄",
            "TNF-α"
        ],
        "역할": [
            "항원 결합에 참여",
            "항원 결합에 참여",
            "항원"
        ]
    })

    st.markdown("### 체인 구성")

    st.dataframe(
        chain_df,
        use_container_width=True,
        hide_index=True,
        key="reference_chain_table"
    )

    structure_fig = make_3d_figure(
        reference_text,
        {
            "C": "#38BDF8",
            "H": "#F59E0B",
            "L": "#10B981"
        },
        "Infliximab - TNF-α"
    )

    st.markdown("### 기준 항체의 3차원 구조")

    st.plotly_chart(
        structure_fig,
        use_container_width=True,
        key="reference_structure_3d"
    )

    st.markdown("### 기준 항체 분석 결과")

    display_result(
        reference_result,
        "reference"
    )

    with st.expander("기준 항체의 아미노산 서열 확인"):

        st.write("중쇄 H")

        st.code(
            reference_result["sequences"]["H"]
        )

        st.write("경쇄 L")

        st.code(
            reference_result["sequences"]["L"]
        )


# =========================================================
# TAB 2. 가상 항체 후보 등록
# =========================================================

with tab2:

    st.subheader("가상 항체 후보 설계 및 등록")

    st.write(
        "가상 항체의 중쇄·경쇄 서열과 TNF-α 복합체 PDB 구조를 "
        "등록하여 분석합니다."
    )

    candidate_name = st.text_input(
        "가상 항체 후보 이름",
        value="Candidate 01",
        key="candidate_name_input"
    )

    st.markdown("### ① 가상 항체 서열 입력")

    candidate_heavy_sequence = st.text_area(
        "가상 항체 중쇄 서열",
        placeholder="아미노산 1문자 코드를 입력하세요. 예: EVQLVESGG...",
        height=100,
        key="candidate_heavy_sequence_input"
    )

    candidate_light_sequence = st.text_area(
        "가상 항체 경쇄 서열",
        placeholder="아미노산 1문자 코드를 입력하세요. 예: DILLTQSP...",
        height=100,
        key="candidate_light_sequence_input"
    )

    st.caption(
        "가능하면 PDB 구조에 포함된 중쇄·경쇄와 같은 서열 범위를 입력하세요. "
        "서열 입력만으로 3차원 구조가 자동 생성되지는 않습니다."
    )

    st.divider()

    st.markdown("### ② 가상 항체의 복합체 구조 업로드")

    candidate_file = st.file_uploader(
        "후보 항체와 TNF-α가 함께 들어 있는 PDB 파일",
        type=["pdb", "ent"],
        key="candidate_pdb_upload",
        help=(
            "TNF-α, 항체 중쇄, 항체 경쇄의 좌표가 "
            "같은 PDB 파일에 포함되어야 합니다."
        )
    )

    if candidate_file is None:

        st.info(
            "후보 구조의 PDB 파일을 업로드하면 구조 평가를 진행할 수 있습니다."
        )

    else:

        try:

            candidate_text = candidate_file.getvalue().decode(
                "utf-8",
                errors="replace"
            )

            candidate_model = parse_structure(
                candidate_text
            )

            candidate_chains = get_chain_ids(
                candidate_model
            )

            if len(candidate_chains) < 3:

                raise ValueError(
                    "TNF-α, 중쇄, 경쇄를 분석하려면 "
                    "PDB 파일에 단백질 체인이 최소 3개 필요합니다."
                )

            st.success(
                f"PDB 파일을 읽었습니다. 확인된 체인: {candidate_chains}"
            )

            st.markdown("### ③ 체인 지정")

            st.caption(
                "PDB 파일에 실제로 표시된 체인 ID를 기준으로 선택하세요."
            )

            antigen_default = (
                candidate_chains.index("C")
                if "C" in candidate_chains
                else 0
            )

            candidate_antigen = st.selectbox(
                "TNF-α 체인",
                candidate_chains,
                index=antigen_default,
                key="candidate_antigen_select"
            )

            antibody_choices = [
                c for c in candidate_chains
                if c != candidate_antigen
            ]

            heavy_default = (
                antibody_choices.index("H")
                if "H" in antibody_choices
                else 0
            )

            candidate_heavy = st.selectbox(
                "항체 중쇄",
                antibody_choices,
                index=heavy_default,
                key="candidate_heavy_select"
            )

            light_choices = [
                c for c in antibody_choices
                if c != candidate_heavy
            ]

            light_default = (
                light_choices.index("L")
                if "L" in light_choices
                else 0
            )

            candidate_light = st.selectbox(
                "항체 경쇄",
                light_choices,
                index=light_default,
                key="candidate_light_select"
            )

            st.markdown("### ④ 후보 구조 분석")

            if st.button(
                "가상 항체 구조 평가하기",
                type="primary",
                key="evaluate_candidate_button"
            ):

                try:

                    validate_chain_selection(
                        candidate_antigen,
                        candidate_heavy,
                        candidate_light
                    )

                    clean_heavy = clean_sequence(
                        candidate_heavy_sequence
                    )

                    clean_light = clean_sequence(
                        candidate_light_sequence
                    )

                    if not clean_heavy or not clean_light:

                        raise ValueError(
                            "중쇄와 경쇄 아미노산 서열을 모두 입력하세요."
                        )

                    with st.spinner(
                        "가상 항체의 구조를 분석하고 있습니다..."
                    ):

                        candidate_result = analyze_complex(
                            candidate_text,
                            candidate_antigen,
                            [
                                candidate_heavy,
                                candidate_light
                            ],
                            cutoff,
                            surface_points
                        )

                    st.session_state["candidate_result"] = {

                        "name": candidate_name,

                        "result": candidate_result,

                        "pdb_text": candidate_text,

                        "file_name": candidate_file.name,

                        "antigen": candidate_antigen,

                        "heavy": candidate_heavy,

                        "light": candidate_light,

                        "heavy_input": clean_heavy,

                        "light_input": clean_light,

                        "cutoff": float(cutoff),

                        "surface_points": int(surface_points)

                    }

                    st.success(
                        "가상 항체 분석이 완료되었습니다."
                    )

                except Exception as error:

                    st.error(
                        f"후보 구조 분석 실패: {error}"
                    )

        except Exception as error:

            st.error(
                f"PDB 파일을 읽거나 체인을 확인하지 못했습니다: {error}"
            )

    # -----------------------------------------------------
    # 등록된 후보 결과 표시
    # -----------------------------------------------------

    if "candidate_result" in st.session_state:

        saved = st.session_state["candidate_result"]

        candidate_result = saved["result"]

        st.divider()

        st.markdown(
            f"### 등록된 후보: {saved['name']}"
        )

        st.caption(
            f"업로드 파일: {saved['file_name']}"
        )

        st.markdown("#### 서열 일치도 확인")

        heavy_identity = compare_sequences(
            saved["heavy_input"],
            candidate_result["sequences"][saved["heavy"]]
        )

        light_identity = compare_sequences(
            saved["light_input"],
            candidate_result["sequences"][saved["light"]]
        )

        c1, c2 = st.columns(2)

        if heavy_identity is not None:

            c1.metric(
                "중쇄 서열 일치도",
                f"{heavy_identity[0]:.1f}%"
            )

            c1.caption(
                f"정렬 범위 피복률: {heavy_identity[1]:.1f}%"
            )

        else:

            c1.warning(
                "중쇄 서열 비교가 불가능합니다."
            )

        if light_identity is not None:

            c2.metric(
                "경쇄 서열 일치도",
                f"{light_identity[0]:.1f}%"
            )

            c2.caption(
                f"정렬 범위 피복률: {light_identity[1]:.1f}%"
            )

        else:

            c2.warning(
                "경쇄 서열 비교가 불가능합니다."
            )

        st.caption(
            "서열 일치도는 입력 서열과 PDB 구조에 기록된 서열의 "
            "일치 여부를 확인하는 지표입니다."
        )

        candidate_colors = {
            saved["antigen"]: "#38BDF8",
            saved["heavy"]: "#F59E0B",
            saved["light"]: "#10B981"
        }

        candidate_fig = make_3d_figure(
            saved["pdb_text"],
            candidate_colors,
            saved["name"]
        )

        st.markdown("#### 후보의 3차원 구조")

        st.plotly_chart(
            candidate_fig,
            use_container_width=True,
            key="candidate_structure_3d"
        )

        st.markdown("#### 후보 구조 분석 결과")

        display_result(
            candidate_result,
            "candidate"
        )


# =========================================================
# TAB 3. 기준 항체와 후보 비교
# =========================================================

with tab3:

    st.subheader(
        "기준 항체와 가상 항체의 구조 비교"
    )

    if "candidate_result" not in st.session_state:

        st.warning(
            "먼저 ② 가상 항체 후보 등록 메뉴에서 후보 구조를 분석하세요."
        )

    else:

        saved = st.session_state["candidate_result"]

        candidate_result = saved["result"]

        if (
            saved["cutoff"] != float(cutoff)
            or saved["surface_points"] != int(surface_points)
        ):

            st.warning(
                "분석 설정이 변경되었습니다. 후보 탭에서 "
                "'가상 항체 구조 평가하기'를 다시 눌러 "
                "기준 항체와 같은 조건으로 후보를 재분석하세요."
            )

        else:

            reference_df = reference_result["contacts"]

            candidate_df = candidate_result["contacts"]

            st.markdown(
                f"### Infliximab vs {saved['name']}"
            )

            st.caption(
                "두 구조에 동일한 거리 기준과 표면 계산 점 개수를 적용했습니다."
            )

            comparison_df = pd.DataFrame(
                [
                    [
                        "접촉 원자쌍 수",
                        reference_result["atom_pairs"],
                        candidate_result["atom_pairs"]
                    ],
                    [
                        "접촉 아미노산 쌍 수",
                        len(reference_df),
                        len(candidate_df)
                    ],
                    [
                        "TNF-α SASA (Å²)",
                        reference_result["antigen_sasa"],
                        candidate_result["antigen_sasa"]
                    ],
                    [
                        "항체 SASA (Å²)",
                        reference_result["antibody_sasa"],
                        candidate_result["antibody_sasa"]
                    ],
                    [
                        "결합 계면 면적 (Å²)",
                        reference_result["interface_area"],
                        candidate_result["interface_area"]
                    ],
                    [
                        "최소 원자 간 거리 (Å)",
                        reference_result["min_distance"],
                        candidate_result["min_distance"]
                    ]
                ],
                columns=[
                    "평가 지표",
                    "기준 항체",
                    "가상 항체"
                ]
            )

            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True,
                key="comparison_metrics_table"
            )

            area_fig = go.Figure()

            area_fig.add_trace(
                go.Bar(
                    x=["기준 항체", "가상 항체"],
                    y=[
                        reference_result["interface_area"],
                        candidate_result["interface_area"]
                    ],
                    text=[
                        f"{reference_result['interface_area']:.1f}",
                        f"{candidate_result['interface_area']:.1f}"
                    ],
                    textposition="auto",
                    name="결합 계면 면적"
                )
            )

            area_fig.update_layout(
                title="항체별 결합 계면 면적",
                yaxis_title="면적 (Å²)",
                height=400
            )

            st.plotly_chart(
                area_fig,
                use_container_width=True,
                key="comparison_area_chart"
            )

            distance_fig = go.Figure()

            if not reference_df.empty:

                distance_fig.add_trace(
                    go.Histogram(
                        x=reference_df["최소 거리(Å)"],
                        name="기준 항체",
                        opacity=0.65
                    )
                )

            if not candidate_df.empty:

                distance_fig.add_trace(
                    go.Histogram(
                        x=candidate_df["최소 거리(Å)"],
                        name="가상 항체",
                        opacity=0.65
                    )
                )

            distance_fig.update_layout(
                barmode="overlay",
                title="접촉 아미노산 쌍의 최소 거리 분포",
                xaxis_title="거리 (Å)",
                yaxis_title="아미노산 쌍 수",
                height=400
            )

            st.plotly_chart(
                distance_fig,
                use_container_width=True,
                key="comparison_distance_chart"
            )

            st.info(
                "접촉 원자 수와 계면 면적은 구조적 비교 지표입니다. "
                "이 값만으로 실제 결합 친화도나 치료 효과를 판정할 수는 없습니다."
            )


# =========================================================
# TAB 4. 수학적 분석
# =========================================================

with tab4:

    st.subheader(
        "미적분을 활용한 수학적 구조 분석"
    )

    st.write(
        "실제 단백질 구조 분석 결과와 고등학교 미적분 개념을 연결합니다."
    )

    # -----------------------------------------------------
    # ① 정적분: 2차원 단면 넓이 모형
    # -----------------------------------------------------

    st.divider()

    st.markdown(
        "## ① 정적분을 이용한 단면 넓이 분석"
    )

    st.write(
        "실제 SASA 계산은 원자 표면에서 용매에 노출된 부분을 "
        "수치적으로 합산합니다. 아래 그래프는 적분의 누적 원리를 "
        "보여주는 별도의 2차원 모형입니다."
    )

    st.warning(
        "아래 단면 넓이는 실제 단백질의 계면 면적이 아닙니다. "
        "실제 표면적은 위의 SASA 분석 결과를 확인하세요."
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        length = st.slider(
            "단면 길이 L",
            2.0,
            12.0,
            8.0,
            0.5,
            key="integral_length"
        )

    with c2:

        height = st.slider(
            "단면의 최대 높이 h",
            0.5,
            5.0,
            2.0,
            0.1,
            key="integral_height"
        )

    with c3:

        remaining = st.slider(
            "결합 후 남은 넓이 비율",
            0.1,
            1.0,
            0.6,
            0.05,
            key="integral_remaining"
        )

    x = np.linspace(
        0,
        length,
        501
    )

    y_before = (
        4 * height * x * (length - x) / length**2
    )

    y_after = (
        remaining * y_before
    )

    dx = np.diff(x)

    # 사다리꼴 넓이의 합으로 정적분 근사
    area_before = float(
        np.sum(
            (y_before[:-1] + y_before[1:]) / 2 * dx
        )
    )

    area_after = float(
        np.sum(
            (y_after[:-1] + y_after[1:]) / 2 * dx
        )
    )

    integral_fig = go.Figure()

    integral_fig.add_trace(
        go.Scatter(
            x=x,
            y=y_before,
            mode="lines",
            fill="tozeroy",
            name="결합 전 모형"
        )
    )

    integral_fig.add_trace(
        go.Scatter(
            x=x,
            y=y_after,
            mode="lines",
            fill="tozeroy",
            name="결합 후 가상 모형"
        )
    )

    integral_fig.update_layout(
        title="정적분을 이용한 단면 넓이 근사",
        xaxis_title="위치 x",
        yaxis_title="높이 f(x)",
        height=400
    )

    st.plotly_chart(
        integral_fig,
        use_container_width=True,
        key="integral_area_chart"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "결합 전 넓이",
        f"{area_before:.3f}"
    )

    c2.metric(
        "결합 후 넓이",
        f"{area_after:.3f}"
    )

    c3.metric(
        "감소한 넓이",
        f"{area_before - area_after:.3f}"
    )

    st.latex(
        r"A=\int_0^L "
        r"\frac{4hx(L-x)}{L^2}\,dx"
        r"=\frac{2hL}{3}"
    )

    st.caption(
        "결합 후 남은 넓이 비율은 사용자가 설정한 가정값입니다."
    )

    # -----------------------------------------------------
    # ② 미분: 기준 거리와 후보 거리의 차이 함수
    # -----------------------------------------------------

    st.divider()

    st.markdown(
        "## ② 미분을 이용한 거리 차이 분석"
    )

    st.write(
        "기준 항체와 가상 항체에서 접촉 아미노산 쌍의 "
        "최소 거리 중앙값을 비교합니다."
    )

    st.info(
        "이 함수는 실제 분자 결합 에너지가 아니라, "
        "후보의 거리 중앙값이 기준값에서 얼마나 벗어나는지를 "
        "나타내는 수학적 모형입니다."
    )

    st.latex(
        r"D(x)=(x-d_0)^2"
    )

    st.latex(
        r"D'(x)=2(x-d_0)"
    )

    reference_median = (
        reference_result["median_distance"]
    )

    candidate_saved = st.session_state.get(
        "candidate_result"
    )

    candidate_median = None

    if candidate_saved is not None:

        candidate_median = (
            candidate_saved["result"]["median_distance"]
        )

    if (
        reference_median is None
        or candidate_median is None
    ):

        st.warning(
            "기준 항체와 가상 항체 모두 접촉 아미노산 쌍이 있어야 분석할 수 있습니다."
        )

    else:

        c1, c2 = st.columns(2)

        c1.metric(
            "기준 항체 거리 중앙값",
            f"{reference_median:.3f} Å"
        )

        c2.metric(
            "가상 항체 거리 중앙값",
            f"{candidate_median:.3f} Å"
        )

        x_min = max(
            0.0,
            min(
                reference_median,
                candidate_median
            ) - 2.0
        )

        x_max = (
            max(
                reference_median,
                candidate_median
            ) + 2.0
        )

        xx = np.linspace(
            x_min,
            x_max,
            400
        )

        distance_difference = (
            xx - reference_median
        )**2

        candidate_function_value = (
            candidate_median - reference_median
        )**2

        candidate_derivative = (
            2 * (
                candidate_median
                - reference_median
            )
        )

        derivative_fig = go.Figure()

        derivative_fig.add_trace(
            go.Scatter(
                x=xx,
                y=distance_difference,
                mode="lines",
                name="D(x)"
            )
        )

        derivative_fig.add_trace(
            go.Scatter(
                x=[candidate_median],
                y=[candidate_function_value],
                mode="markers",
                marker={"size": 12},
                name="가상 항체의 거리 중앙값"
            )
        )

        derivative_fig.add_vline(
            x=reference_median,
            line_dash="dash",
            annotation_text="기준 항체 거리"
        )

        derivative_fig.update_layout(
            title="기준 항체와 후보의 거리 차이 함수",
            xaxis_title="거리 x (Å)",
            yaxis_title="거리 차이의 제곱",
            height=400
        )

        st.plotly_chart(
            derivative_fig,
            use_container_width=True,
            key="derivative_distance_chart"
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "거리 차이 함수값",
            f"{candidate_function_value:.4f}"
        )

        c2.metric(
            "도함수 값",
            f"{candidate_derivative:.4f}"
        )

        if candidate_derivative > 0:

            st.write(
                "후보의 거리 중앙값이 기준 거리보다 큰 쪽에 있습니다."
            )

        elif candidate_derivative < 0:

            st.write(
                "후보의 거리 중앙값이 기준 거리보다 작은 쪽에 있습니다."
            )

        else:

            st.success(
                "두 항체의 거리 중앙값이 같습니다."
            )

        st.caption(
            "도함수는 이 거리 차이 함수의 변화율을 나타냅니다. "
            "실제 결합 안정성이나 결합 친화도를 의미하지 않습니다."
        )


# =========================================================
# 14. 연구 해석 시 주의사항
# =========================================================

st.divider()

st.markdown(
    "## 연구 해석 시 주의사항"
)

st.write(
    "본 프로그램은 실제 단백질 구조 데이터에서 원자 간 거리와 "
    "용매 접근 가능 표면적을 계산하고, 가상 항체 후보의 구조적 "
    "특성을 기준 항체와 비교하는 교육용 분석 프로그램입니다."
)

st.write(
    "가상 항체의 3차원 구조는 별도의 구조 예측 과정을 통해 "
    "준비해야 합니다. 서열 입력만으로 구조가 자동 생성되지는 않습니다."
)

st.write(
    "접촉 원자 수와 표면적만으로 실제 결합 친화도나 치료 효과를 "
    "확정할 수 없습니다. 실제 친화도 평가에는 별도의 물리화학적 "
    "분석과 실험적 검증이 필요합니다."
)

st.caption(
    "Virtual Antibody Design & Evaluation | "
    "Python · Streamlit · Biopython · NumPy · SciPy · Plotly"
)
