
import io
import copy
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import requests
import streamlit as st

from Bio.PDB import PDBParser, ShrakeRupley
from Bio.PDB.Polypeptide import is_aa
from Bio.Align import PairwiseAligner
from scipy.spatial import cKDTree


# =========================================================
# 1. 기본 설정
# =========================================================

st.set_page_config(
    page_title="Virtual Antibody Analyzer",
    page_icon="🧬",
    layout="wide"
)

st.markdown("""
<style>
.title {
    font-size: 2.1rem;
    font-weight: 800;
}
.description {
    color: #64748b;
    font-size: 1rem;
}
.metric-box {
    padding: 15px;
    border-radius: 12px;
    background-color: rgba(100, 116, 139, 0.08);
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 2. 기준 항체: TNF-alpha + Infliximab (PDB 4G3Y)
# =========================================================

REFERENCE_ID = "4G3Y"

REFERENCE_ANTIGEN = "C"
REFERENCE_HEAVY = "H"
REFERENCE_LIGHT = "L"


@st.cache_data(ttl=86400)
def download_reference():

    url = (
        f"https://files.rcsb.org/download/"
        f"{REFERENCE_ID}.pdb"
    )

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    if "ATOM" not in response.text:
        raise ValueError("PDB 원자 데이터를 찾을 수 없습니다.")

    return response.text


# =========================================================
# 3. PDB 파일 읽기
# =========================================================

def parse_structure(pdb_text):

    parser = PDBParser(QUIET=True)

    structure = parser.get_structure(
        "protein_complex",
        io.StringIO(pdb_text)
    )

    return next(structure.get_models())


def get_chain_ids(model):

    return [chain.id for chain in model]


# =========================================================
# 4. 아미노산 서열 추출
# =========================================================

AA_MAP = {
    "ALA": "A", "ARG": "R", "ASN": "N",
    "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H",
    "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M"
}


def extract_sequence(chain):

    sequence = []

    for residue in chain:

        if is_aa(residue, standard=False):

            sequence.append(
                AA_MAP.get(residue.resname.upper(), "X")
            )

    return "".join(sequence)


def clean_sequence(sequence):

    return re.sub(
        r"[^ACDEFGHIKLMNPQRSTVWYX]",
        "",
        sequence.upper()
    )


def compare_sequences(sequence1, sequence2):

    sequence1 = clean_sequence(sequence1)
    sequence2 = clean_sequence(sequence2)

    if not sequence1 or not sequence2:
        return None

    aligner = PairwiseAligner()

    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -4
    aligner.extend_gap_score = -0.5

    alignment = aligner.align(
        sequence1,
        sequence2
    )[0]

    indices = alignment.indices

    paired = [
        (i, j)
        for i, j in zip(indices[0], indices[1])
        if i >= 0 and j >= 0
    ]

    if not paired:
        return None

    matches = sum(
        sequence1[i] == sequence2[j]
        for i, j in paired
    )

    identity = matches / len(paired) * 100

    coverage = len(paired) / min(
        len(sequence1),
        len(sequence2)
    ) * 100

    return identity, coverage


# =========================================================
# 5. 원자 좌표 추출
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

            # 수소 원자는 제외
            if element in ("H", "D"):
                continue

            coordinates.append(
                atom.coord.astype(float)
            )

            insertion_code = residue.id[2].strip()

            residue_name = (
                f"{chain.id}:"
                f"{residue.resname}"
                f"{residue.id[1]}"
                f"{insertion_code}"
            )

            metadata.append({
                "residue": residue_name,
                "atom": atom.name
            })

    if not coordinates:

        return np.empty((0, 3)), []

    return np.array(coordinates), metadata


# =========================================================
# 6. 원자 간 거리 및 접촉 아미노산 계산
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

        antibody_coords.extend(coords)
        antibody_meta.extend(meta)

    antibody_coords = np.array(antibody_coords)

    if len(antigen_coords) == 0:
        raise ValueError("항원 원자 좌표가 없습니다.")

    if len(antibody_coords) == 0:
        raise ValueError("항체 원자 좌표가 없습니다.")

    antigen_tree = cKDTree(antigen_coords)
    antibody_tree = cKDTree(antibody_coords)

    neighbors = antigen_tree.query_ball_tree(
        antibody_tree,
        r=cutoff
    )

    residue_pairs = {}

    atom_pair_count = 0

    min_distance = float("inf")

    for i, indices in enumerate(neighbors):

        for j in indices:

            distance = np.linalg.norm(
                antigen_coords[i] -
                antibody_coords[j]
            )

            atom_pair_count += 1

            min_distance = min(
                min_distance,
                distance
            )

            key = (
                antigen_meta[i]["residue"],
                antibody_meta[j]["residue"]
            )

            if key not in residue_pairs:

                residue_pairs[key] = {
                    "최소 거리(Å)": distance,
                    "접촉 원자쌍 수": 1
                }

            else:

                residue_pairs[key][
                    "최소 거리(Å)"
                ] = min(
                    residue_pairs[key][
                        "최소 거리(Å)"
                    ],
                    distance
                )

                residue_pairs[key][
                    "접촉 원자쌍 수"
                ] += 1

    rows = []

    for key, value in residue_pairs.items():

        rows.append({

            "TNF-α 아미노산": key[0],

            "항체 아미노산": key[1],

            "최소 거리(Å)": value[
                "최소 거리(Å)"
            ],

            "접촉 원자쌍 수": value[
                "접촉 원자쌍 수"
            ]

        })

    columns = [
        "TNF-α 아미노산",
        "항체 아미노산",
        "최소 거리(Å)",
        "접촉 원자쌍 수"
    ]

    df = pd.DataFrame(
        rows,
        columns=columns
    )

    if not df.empty:

        df = df.sort_values(
            "최소 거리(Å)"
        ).reset_index(drop=True)

        median_distance = float(
            df["최소 거리(Å)"].median()
        )

    else:

        median_distance = None
        min_distance = None

    return {
        "contacts": df,
        "atom_pairs": atom_pair_count,
        "min_distance": min_distance,
        "median_distance": median_distance
    }


# =========================================================
# 7. 표면적 계산: SASA
# =========================================================

def calculate_sasa(
    original_model,
    selected_chains,
    n_points=100
):

    model = copy.deepcopy(original_model)

    # 분석할 체인만 남김
    for chain in list(model):

        if chain.id not in selected_chains:

            model.detach_child(chain.id)

            continue

        for residue in list(chain):

            # 아미노산 이외의 물질 제거
            if not is_aa(residue, standard=False):

                chain.detach_child(residue.id)

                continue

            for atom in list(residue):

                element = (
                    atom.element or ""
                ).strip().upper()

                if element in ("H", "D"):

                    residue.detach_child(atom.id)

    if not list(model.get_atoms()):

        raise ValueError("표면적을 계산할 원자가 없습니다.")

    # Shrake-Rupley 알고리즘
    # 원자 표면을 여러 점으로 근사하여 SASA 계산

    sr = ShrakeRupley(
        n_points=n_points
    )

    sr.compute(
        model,
        level="A"
    )

    total_area = sum(
        float(atom.sasa)
        for atom in model.get_atoms()
    )

    return total_area


# =========================================================
# 8. 복합체 전체 분석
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

    selected_chains = [
        antigen_id
    ] + list(antibody_ids)

    for chain_id in selected_chains:

        if chain_id not in available_chains:

            raise ValueError(
                f"체인 {chain_id}을 찾을 수 없습니다."
            )

    distance_result = calculate_contacts(
        model,
        antigen_id,
        antibody_ids,
        cutoff
    )

    # 결합 전 각각의 표면적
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

    # 결합 후 복합체의 표면적
    complex_sasa = calculate_sasa(
        model,
        selected_chains,
        surface_points
    )

    # 총 buried surface area
    bsa = (
        antigen_sasa
        + antibody_sasa
        - complex_sasa
    )

    # 계면 한쪽 기준 면적
    interface_area = bsa / 2

    sequences = {}

    for chain_id in selected_chains:

        sequences[chain_id] = extract_sequence(
            model[chain_id]
        )

    return {

        **distance_result,

        "antigen_sasa": antigen_sasa,

        "antibody_sasa": antibody_sasa,

        "complex_sasa": complex_sasa,

        "bsa": bsa,

        "interface_area": interface_area,

        "sequences": sequences,

        "cutoff": cutoff

    }


# =========================================================
# 9. 3차원 구조 시각화
# =========================================================

def make_3d_figure(
    pdb_text,
    chain_colors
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
                f"{residue.resname} "
                f"{residue.id[1]}"
            )

        fig.add_trace(

            go.Scatter3d(

                x=x_values,
                y=y_values,
                z=z_values,

                mode="markers",

                name=f"Chain {chain_id}",

                text=labels,

                hovertemplate=(
                    "Chain: " + chain_id +
                    "<br>%{text}" +
                    "<extra></extra>"
                ),

                marker=dict(
                    size=3,
                    color=color
                )

            )

        )

    fig.update_layout(

        title="단백질 3차원 구조",

        height=520,

        scene=dict(
            xaxis_title="X (Å)",
            yaxis_title="Y (Å)",
            zaxis_title="Z (Å)",
            aspectmode="data"
        ),

        margin=dict(
            l=0,
            r=0,
            b=0,
            t=50
        )

    )

    return fig


# =========================================================
# 10. 분석 결과 출력
# =========================================================

def display_result(result):

    df = result["contacts"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "접촉 원자쌍",
        f"{result['atom_pairs']:,}"
    )

    col2.metric(
        "접촉 아미노산 쌍",
        f"{len(df):,}"
    )

    col3.metric(
        "계면 면적",
        f"{result['interface_area']:.1f} Å²"
    )

    if result["min_distance"] is None:

        minimum_text = "없음"

    else:

        minimum_text = (
            f"{result['min_distance']:.2f} Å"
        )

    col4.metric(
        "최소 원자 거리",
        minimum_text
    )

    st.markdown("### 접촉 아미노산 분석")

    if df.empty:

        st.warning(
            "설정한 거리 범위에서 접촉이 발견되지 않았습니다."
        )

    else:

        st.dataframe(
            df.head(100),
            use_container_width=True,
            hide_index=True
        )

        fig = px.histogram(

            df,

            x="최소 거리(Å)",

            nbins=20,

            title="아미노산 간 최소 거리 분포",

            labels={
                "최소 거리(Å)": "최소 거리 (Å)"
            }

        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.download_button(

            "접촉 아미노산 데이터 CSV 저장",

            df.to_csv(
                index=False,
                encoding="utf-8-sig"
            ),

            file_name="antibody_contacts.csv",

            mime="text/csv"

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
        hide_index=True
    )

    st.info(
        f"두 단백질이 결합하면서 가려진 전체 표면적은 "
        f"{result['bsa']:.1f} Å²이고, "
        f"계면 한쪽 기준 면적은 "
        f"{result['interface_area']:.1f} Å²입니다."
    )

    st.caption(
        "SASA는 원자 표면의 노출된 부분을 점으로 근사하여 "
        "계산한 용매 접근 가능 표면적입니다."
    )


# =========================================================
# 11. 메인 화면
# =========================================================

st.markdown(
    '<div class="title">'
    '🧬 Virtual Antibody Design & Evaluation'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="description">'
    'TNF-α 항체 후보의 구조적 적합성을 수학적으로 분석하는 프로그램'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("---")


# =========================================================
# 12. 사이드바
# =========================================================

st.sidebar.title("⚙️ 분석 설정")

cutoff = st.sidebar.slider(
    "접촉 판정 거리 (Å)",
    min_value=2.0,
    max_value=10.0,
    value=5.0,
    step=0.5
)

surface_points = st.sidebar.slider(
    "표면 계산 점 개수",
    min_value=50,
    max_value=300,
    value=100,
    step=50
)

st.sidebar.caption(
    "표면 계산 점이 많을수록 표면적 근사가 세밀해지지만 "
    "계산 시간이 늘어날 수 있습니다."
)

st.sidebar.markdown("---")

st.sidebar.write(
    "기준 항체: Infliximab"
)

st.sidebar.write(
    "기준 PDB: 4G3Y"
)

st.sidebar.write(
    "TNF-α: Chain C"
)

st.sidebar.write(
    "중쇄: Chain H"
)

st.sidebar.write(
    "경쇄: Chain L"
)


# =========================================================
# 13. 기준 구조 자동 분석
# =========================================================

try:

    with st.spinner(
        "기준 항체의 구조를 분석하고 있습니다..."
    ):

        reference_text = download_reference()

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
        f"기준 구조 분석 오류: {error}"
    )

    st.stop()


# =========================================================
# 14. 분석 페이지 구성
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

    st.subheader(
        "기준 항체: Infliximab"
    )

    st.write(
        "실제 TNF-α와 인플릭시맙 Fab의 결합 구조를 "
        "기준 데이터로 사용합니다."
    )

    st.markdown(
        "[RCSB PDB 4G3Y 구조 확인]"
        "(https://www.rcsb.org/structure/4G3Y)"
    )

    st.markdown("### 체인 구성")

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

    st.dataframe(
        chain_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### 기준 구조 시각화")

    fig = make_3d_figure(

        reference_text,

        {
            "C": "#38BDF8",
            "H": "#F59E0B",
            "L": "#10B981"
        }

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("### 기준 항체의 분석 결과")

    display_result(reference_result)

    with st.expander(
        "기준 항체 아미노산 서열 확인"
    ):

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

    st.subheader(
        "가상 항체 후보 설계 및 등록"
    )

    st.write(
        "새로운 항체 후보의 중쇄와 경쇄 서열을 입력하고 "
        "해당 서열로 구성한 TNF-α 복합체 구조를 등록합니다."
    )

    candidate_name = st.text_input(

        "가상 항체 후보 이름",

        value="Candidate 01"

    )

    st.markdown("### ① 가상 항체 서열 입력")

    candidate_heavy_sequence = st.text_area(

        "가상 항체 중쇄 서열",

        placeholder=(
            "아미노산 1문자 코드를 입력하세요. "
            "예: EVQLVESGG..."
        ),

        height=100

    )

    candidate_light_sequence = st.text_area(

        "가상 항체 경쇄 서열",

        placeholder=(
            "아미노산 1문자 코드를 입력하세요. "
            "예: DIQMTQSP..."
        ),

        height=100

    )

    st.caption(
        "가능하면 PDB 구조에 포함된 중쇄·경쇄와 "
        "동일한 서열 범위를 입력하세요. "
        "서열 입력만으로 3차원 구조가 생성되지는 않습니다."
    )

    st.markdown("---")

    st.markdown("### ② 가상 항체의 복합체 구조 업로드")

    candidate_file = st.file_uploader(

        "후보 항체와 TNF-α가 함께 들어 있는 PDB 파일",

        type=["pdb", "ent"],

        help=(
            "중쇄, 경쇄, TNF-α의 원자 좌표가 "
            "같은 좌표계에 들어 있는 복합체 구조여야 합니다."
        )

    )

    if candidate_file is None:

        st.info(
            "후보 구조의 PDB 파일을 업로드하면 "
            "구조 평가를 진행할 수 있습니다."
        )

    else:

        candidate_text = candidate_file.getvalue().decode(
            "utf-8",
            errors="replace"
        )

        try:

            candidate_model = parse_structure(
                candidate_text
            )

            candidate_chains = get_chain_ids(
                candidate_model
            )

            st.success(
                f"PDB 파일을 읽었습니다. "
                f"확인된 체인: {candidate_chains}"
            )

            st.markdown("### ③ 체인 지정")

            st.write(
                "업로드한 구조에서 각 체인이 "
                "어떤 단백질을 의미하는지 지정하세요."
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

                key="candidate_antigen"

            )

            antibody_choices = [

                chain for chain in candidate_chains

                if chain != candidate_antigen

            ]

            if not antibody_choices:

                st.error(
                    "항체 체인을 선택할 수 없습니다."
                )

            else:

                heavy_default = (

                    antibody_choices.index("H")
                    if "H" in antibody_choices
                    else 0

                )

                candidate_heavy = st.selectbox(

                    "항체 중쇄",

                    antibody_choices,

                    index=heavy_default,

                    key="candidate_heavy"

                )

                light_choices = [

                    chain for chain in antibody_choices

                    if chain != candidate_heavy

                ]

                light_options = [
                    "사용하지 않음"
                ] + light_choices

                light_default = (

                    light_choices.index("L") + 1
                    if "L" in light_choices
                    else 0

                )

                candidate_light = st.selectbox(

                    "항체 경쇄",

                    light_options,

                    index=light_default,

                    key="candidate_light"

                )

                antibody_ids = [
                    candidate_heavy
                ]

                if candidate_light != "사용하지 않음":

                    antibody_ids.append(
                        candidate_light
                    )

                st.markdown("### ④ 후보 구조 분석")

                if st.button(
                    "가상 항체 구조 평가하기",
                    type="primary"
                ):

                    with st.spinner(
                        "가상 항체의 구조를 분석하고 있습니다..."
                    ):

                        try:

                            result = analyze_complex(

                                candidate_text,

                                candidate_antigen,

                                antibody_ids,

                                cutoff,

                                surface_points

                            )

                            st.session_state[
                                "candidate_result"
                            ] = {

                                "name": candidate_name,

                                "result": result,

                                "pdb_text": candidate_text,

                                "antigen": candidate_antigen,

                                "heavy": candidate_heavy,

                                "light": candidate_light,

                                "heavy_input": clean_sequence(
                                    candidate_heavy_sequence
                                ),

                                "light_input": clean_sequence(
                                    candidate_light_sequence
                                )

                            }

                            st.success(
                                "가상 항체 분석이 완료되었습니다."
                            )

                        except Exception as error:

                            st.error(
                                f"분석 실패: {error}"
                            )

        except Exception as error:

            st.error(
                f"PDB 파일을 읽지 못했습니다: {error}"
            )


    # 등록된 후보 결과 표시

    if "candidate_result" in st.session_state:

        saved = st.session_state[
            "candidate_result"
        ]

        st.markdown("---")

        st.markdown(
            f"### 등록된 후보: {saved['name']}"
        )

        candidate_result = saved["result"]

        # 입력 서열과 구조 서열의 일치 확인

        structure_heavy = candidate_result[
            "sequences"
        ][saved["heavy"]]

        structure_light = (
            candidate_result["sequences"].get(
                saved["light"], ""
            )
            if saved["light"] != "사용하지 않음"
            else ""
        )

        st.markdown("#### 서열 일치 확인")

        if saved["heavy_input"]:

            heavy_identity = compare_sequences(

                saved["heavy_input"],

                structure_heavy

            )

            if heavy_identity:

                st.write(
                    "중쇄 입력 서열과 PDB 구조 서열의 "
                    f"일치도: {heavy_identity[0]:.1f}%"
                )

                st.caption(
                    f"정렬 범위의 피복률: "
                    f"{heavy_identity[1]:.1f}%"
                )

        if saved["light_input"] and structure_light:

            light_identity = compare_sequences(

                saved["light_input"],

                structure_light

            )

            if light_identity:

                st.write(
                    "경쇄 입력 서열과 PDB 구조 서열의 "
                    f"일치도: {light_identity[0]:.1f}%"
                )

                st.caption(
                    f"정렬 범위의 피복률: "
                    f"{light_identity[1]:.1f}%"
                )

        st.caption(
            "서열 일치도는 입력 서열과 구조 파일이 "
            "서로 일치하는지 확인하기 위한 지표입니다."
        )

        st.markdown("#### 후보의 3차원 구조")

        fig = make_3d_figure(

            saved["pdb_text"],

            {
                saved["antigen"]: "#38BDF8",
                saved["heavy"]: "#F59E0B",
                **(
                    {
                        saved["light"]: "#10B981"
                    }
                    if saved["light"] != "사용하지 않음"
                    else {}
                )
            }

        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        display_result(candidate_result)


# =========================================================
# TAB 3. 기준 항체와 가상 후보 비교
# =========================================================

with tab3:

    st.subheader(
        "기준 항체와 가상 항체의 구조 비교"
    )

    if "candidate_result" not in st.session_state:

        st.warning(
            "먼저 ② 가상 항체 후보 등록 메뉴에서 "
            "후보 구조를 분석하세요."
        )

    else:

        saved = st.session_state[
            "candidate_result"
        ]

        candidate_result = saved["result"]

        reference_df = reference_result["contacts"]

        candidate_df = candidate_result["contacts"]

        st.markdown(
            f"### 기준 항체 vs {saved['name']}"
        )

        # 비교 데이터 작성

        comparison_rows = [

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

        ]

        comparison_df = pd.DataFrame(

            comparison_rows,

            columns=[
                "평가 지표",
                "기준 항체",
                "가상 항체"
            ]

        )

        st.dataframe(

            comparison_df,

            use_container_width=True,

            hide_index=True

        )

        st.markdown("### 결합 계면 면적 비교")

        area_fig = go.Figure()

        area_fig.add_trace(

            go.Bar(

                x=[
                    "기준 항체",
                    "가상 항체"
                ],

                y=[
                    reference_result["interface_area"],
                    candidate_result["interface_area"]
                ],

                text=[
                    f"{reference_result['interface_area']:.1f}",
                    f"{candidate_result['interface_area']:.1f}"
                ],

                textposition="auto"

            )

        )

        area_fig.update_layout(

            title="항체별 결합 계면 면적",

            yaxis_title="면적 (Å²)",

            height=400

        )

        st.plotly_chart(
            area_fig,
            use_container_width=True
        )

        st.markdown("### 접촉 거리 분포 비교")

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

            use_container_width=True

        )

        st.info(
            "접촉 수가 많거나 계면 면적이 넓다는 사실만으로 "
            "항체의 결합 친화도가 더 높다고 판단할 수는 없습니다. "
            "이 지표들은 구조적 비교에 활용됩니다."
        )


# =========================================================
# TAB 4. 미적분을 활용한 수학적 분석
# =========================================================

with tab4:

    st.subheader(
        "수학적 모델을 이용한 구조 분석"
    )

    st.write(
        "실제 단백질 구조 분석 결과와 "
        "고등학교 미적분 개념을 연결합니다."
    )

    st.markdown("---")

    # -----------------------------------------------------
    # 4-1. 정적분과 표면적 근사
    # -----------------------------------------------------

    st.markdown(
        "## ① 정적분과 표면적 계산"
    )

    st.write(
        "실제 구조의 SASA는 원자 표면에서 "
        "외부에 노출된 작은 면적들을 합산하여 근사합니다. "
        "이는 작은 면적 조각들을 누적하는 적분의 원리와 연결됩니다."
    )

    st.latex(
        r"A \\approx \\sum_{i=1}^{n}\\Delta A_i"
    )

    st.write(
        "아래에서는 단백질 표면의 단면을 "
        "포물선으로 단순화하여 정적분을 직접 계산합니다."
    )

    st.warning(
        "아래 단면 모형의 넓이는 실제 PDB의 계면 면적이 아니라 "
        "정적분 학습을 위한 별도의 2차원 모형입니다."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        L = st.slider(

            "단면 길이 L",

            2.0, 12.0, 8.0,

            0.5,

            key="integral_L"

        )

    with col2:

        h = st.slider(

            "단면의 최대 높이 h",

            0.5, 5.0, 2.0,

            0.1,

            key="integral_h"

        )

    with col3:

        remaining = st.slider(

            "결합 후 남은 넓이 비율",

            0.1, 1.0, 0.6,

            0.05,

            key="integral_ratio"

        )

    x = np.linspace(
        0,
        L,
        501
    )

    y_before = (
        4 * h * x * (L - x) / L**2
    )

    y_after = (
        remaining * y_before
    )

    # 사다리꼴 근사 합산
    # 구간별 작은 넓이를 더해 정적분을 근사

    dx = np.diff(x)

    area_before = np.sum(

        (y_before[:-1] + y_before[1:])
        / 2
        * dx

    )

    area_after = np.sum(

        (y_after[:-1] + y_after[1:])
        / 2
        * dx

    )

    integral_fig = go.Figure()

    integral_fig.add_trace(

        go.Scatter(

            x=x,

            y=y_before,

            mode="lines",

            fill="tozeroy",

            name="결합 전"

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

        use_container_width=True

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
        r"A=\\int_0^L"
        r"\\frac{4hx(L-x)}{L^2}\\,dx"
        r"=\\frac{2hL}{3}"
    )

    # -----------------------------------------------------
    # 4-2. 미분과 거리 차이 함수
    # -----------------------------------------------------

    st.markdown("---")

    st.markdown(
        "## ② 미분을 이용한 결합 거리 차이 분석"
    )

    st.write(
        "기준 항체와 가상 항체의 접촉 아미노산 쌍에 대한 "
        "최소 거리의 중앙값을 비교합니다."
    )

    st.info(
        "여기서 만드는 함수는 실제 결합 에너지가 아닙니다. "
        "기준 항체의 거리 분포에서 얼마나 벗어났는지를 "
        "살펴보는 수학적 함수입니다."
    )

    reference_median = (
        reference_result["median_distance"]
    )

    candidate_median = None

    if "candidate_result" in st.session_state:

        candidate_median = (
            st.session_state[
                "candidate_result"
            ]["result"]["median_distance"]
        )

    if (
        reference_median is None
        or candidate_median is None
    ):

        st.warning(
            "두 항체 모두 접촉 아미노산이 있어야 "
            "거리 차이를 분석할 수 있습니다."
        )

    else:

        st.latex(
            r"D(x)=(x-d_0)^2"
        )

        st.write(
            "d₀는 기준 항체의 접촉 아미노산 쌍 "
            "최소 거리의 중앙값입니다."
        )

        st.latex(
            r"D'(x)=2(x-d_0)"
        )

        st.markdown("### 실제 분석값")

        c1, c2 = st.columns(2)

        c1.metric(
            "기준 항체 거리 중앙값",
            f"{reference_median:.3f} Å"
        )

        c2.metric(
            "가상 항체 거리 중앙값",
            f"{candidate_median:.3f} Å"
        )

        # 거리 차이 함수
        x_min = max(
            0,
            min(
                reference_median,
                candidate_median
            ) - 2
        )

        x_max = max(
            reference_median,
            candidate_median
        ) + 2

        xx = np.linspace(
            x_min,
            x_max,
            400
        )

        D = (
            xx - reference_median
        )**2

        D_candidate = (
            candidate_median - reference_median
        )**2

        derivative_candidate = (
            2 * (
                candidate_median
                - reference_median
            )
        )

        derivative_fig = go.Figure()

        derivative_fig.add_trace(

            go.Scatter(

                x=xx,

                y=D,

                mode="lines",

                name="D(x)"

            )

        )

        derivative_fig.add_trace(

            go.Scatter(

                x=[candidate_median],

                y=[D_candidate],

                mode="markers",

                marker=dict(
                    size=12,
                    color="#F59E0B"
                ),

                name="가상 항체 위치"

            )

        )

        derivative_fig.add_vline(

            x=reference_median,

            line_dash="dash",

            annotation_text="기준 항체의 중앙값"

        )

        derivative_fig.update_layout(

            title="기준 거리와 가상 후보 거리의 차이 함수",

            xaxis_title="거리 x (Å)",

            yaxis_title="거리 차이의 제곱",

            height=400

        )

        st.plotly_chart(

            derivative_fig,

            use_container_width=True

        )

        c1, c2 = st.columns(2)

        c1.metric(
            "거리 차이 함수값",
            f"{D_candidate:.4f}"
        )

        c2.metric(
            "도함수 값",
            f"{derivative_candidate:.4f}"
        )

        if derivative_candidate > 0:

            st.write(
                "가상 항체의 거리 중앙값이 "
                "기준 항체보다 큰 쪽에 있습니다."
            )

        elif derivative_candidate < 0:

            st.write(
                "가상 항체의 거리 중앙값이 "
                "기준 항체보다 작은 쪽에 있습니다."
            )

        else:

            st.success(
                "두 거리 중앙값이 같습니다."
            )

        st.caption(
            "이 함수는 기준값과의 차이를 수학적으로 표현한 것이며, "
            "항체의 결합 안정성이나 결합 친화도를 직접 측정하지 않습니다."
        )


# =========================================================
# 15. 마무리
# =========================================================

st.markdown("---")

st.markdown(
    "### 연구 해석 시 주의사항"
)

st.write(
    "본 프로그램은 실제 단백질 구조 데이터에서 "
    "거리와 표면적을 계산하고, 가상 후보의 구조적 특징을 "
    "기준 항체와 비교하는 교육용 분석 프로그램입니다."
)

st.write(
    "접촉 원자 수, 표면적, 거리 차이만으로 "
    "실제 결합 친화도나 치료 효과를 확정할 수 없습니다. "
    "정확한 결합 친화도 평가에는 별도의 물리화학적 분석과 "
    "실험적 검증이 필요합니다."
)

st.caption(
    "Virtual Antibody Design & Evaluation | "
    "Python · Streamlit · Biopython · NumPy · SciPy · Plotly"
)
