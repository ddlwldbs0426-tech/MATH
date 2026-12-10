
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components

from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa
from scipy.spatial import cKDTree

try:
    import py3Dmol
except ImportError:
    py3Dmol = None


# ==================================================
# 1. 기본 화면 설정
# ==================================================

st.set_page_config(
    page_title="TNF-α & Antibody Analyzer",
    page_icon="🧬",
    layout="wide"
)

st.markdown("""
<style>
.main-title {
    font-size: 2.2rem;
    font-weight: 800;
}
.subtitle {
    color: #64748b;
    font-size: 1rem;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# 2. PDB 구조 데이터 불러오기
# ==================================================

@st.cache_data(ttl=86400)
def download_pdb(pdb_id):

    pdb_id = pdb_id.strip().upper()

    if not re.fullmatch(r"[0-9][A-Z0-9]{3}", pdb_id):
        raise ValueError("올바른 PDB ID를 입력하세요.")

    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    if "ATOM" not in response.text:
        raise ValueError("원자 좌표를 찾을 수 없습니다.")

    return response.text


def parse_pdb(pdb_text, pdb_id):

    parser = PDBParser(QUIET=True)

    structure = parser.get_structure(
        pdb_id,
        io.StringIO(pdb_text)
    )

    return structure[0]


def chain_role(pdb_id, chain_id):

    if pdb_id == "4G3Y":

        roles = {
            "A": "항체 경쇄",
            "L": "항체 경쇄",
            "B": "항체 중쇄",
            "H": "항체 중쇄",
            "C": "TNF-α"
        }

        return roles.get(chain_id, "단백질 체인")

    return "단백질 체인"


# ==================================================
# 3. 원자 좌표 추출
# ==================================================

def extract_atoms(chain):

    coordinates = []
    metadata = []

    for residue in chain:

        if not is_aa(residue, standard=False):
            continue

        for atom in residue:

            element = (atom.element or "").upper()

            # 수소 원자 제외
            if element in ("H", "D"):
                continue

            coordinates.append(atom.coord.astype(float))

            metadata.append({
                "residue": (
                    f"{chain.id}:"
                    f"{residue.resname}"
                    f"{residue.id[1]}"
                ),
                "atom": atom.name
            })

    if not coordinates:
        return np.empty((0, 3)), []

    return np.array(coordinates), metadata


# ==================================================
# 4. 원자 간 거리 계산
# ==================================================

def calculate_distances(
    pdb_text,
    pdb_id,
    antigen_id,
    antibody_ids,
    cutoff
):

    model = parse_pdb(pdb_text, pdb_id)

    if antigen_id not in model:
        raise ValueError("항원 체인을 찾을 수 없습니다.")

    antigen_coords, antigen_meta = extract_atoms(
        model[antigen_id]
    )

    antibody_coords = []
    antibody_meta = []

    for chain_id in antibody_ids:

        if chain_id not in model:
            continue

        coords, meta = extract_atoms(model[chain_id])

        if len(coords):
            antibody_coords.extend(coords)
            antibody_meta.extend(meta)

    antibody_coords = np.array(antibody_coords)

    if len(antigen_coords) == 0 or len(antibody_coords) == 0:
        raise ValueError("분석할 원자 좌표가 부족합니다.")

    # 공간좌표를 이용한 거리 계산
    antigen_tree = cKDTree(antigen_coords)
    antibody_tree = cKDTree(antibody_coords)

    neighbors = antigen_tree.query_ball_tree(
        antibody_tree,
        r=cutoff
    )

    results = {}
    atom_pair_count = 0
    minimum_distance = float("inf")

    for i, indices in enumerate(neighbors):

        for j in indices:

            distance = np.linalg.norm(
                antigen_coords[i] - antibody_coords[j]
            )

            atom_pair_count += 1
            minimum_distance = min(
                minimum_distance,
                distance
            )

            key = (
                antigen_meta[i]["residue"],
                antibody_meta[j]["residue"]
            )

            if key not in results:

                results[key] = {
                    "최소 거리(Å)": distance,
                    "접촉 원자쌍 수": 1
                }

            else:

                results[key]["최소 거리(Å)"] = min(
                    results[key]["최소 거리(Å)"],
                    distance
                )

                results[key]["접촉 원자쌍 수"] += 1

    rows = []

    for (antigen, antibody), values in results.items():

        rows.append({
            "TNF-α 아미노산": antigen,
            "항체 아미노산": antibody,
            "최소 거리(Å)": values["최소 거리(Å)"],
            "접촉 원자쌍 수": values["접촉 원자쌍 수"]
        })

    df = pd.DataFrame(rows)

    if not df.empty:
        df = df.sort_values("최소 거리(Å)")

    return df, atom_pair_count, minimum_distance


# ==================================================
# 5. 3차원 단백질 구조 시각화
# ==================================================

def show_structure(
    pdb_text,
    antigen_chain,
    antibody_chains
):

    if py3Dmol is None:

        st.info(
            "3차원 뷰어를 사용하려면 py3Dmol을 설치하세요."
        )

        return

    view = py3Dmol.view(
        width=1000,
        height=500
    )

    view.addModel(pdb_text, "pdb")

    view.setStyle(
        {},
        {"cartoon": {"color": "#CBD5E1"}}
    )

    view.setStyle(
        {"chain": antigen_chain},
        {"cartoon": {"color": "#38BDF8"}}
    )

    for chain in antibody_chains:

        view.setStyle(
            {"chain": chain},
            {"cartoon": {"color": "#F59E0B"}}
        )

    view.setBackgroundColor("#FFFFFF")
    view.zoomTo()

    components.html(
        view._make_html(),
        height=520
    )


# ==================================================
# 6. 사이드바 설정
# ==================================================

st.sidebar.title("🧬 분석 설정")

pdb_id = st.sidebar.text_input(
    "PDB ID",
    value="4G3Y"
).strip().upper()

if "pdb_text" not in st.session_state:
    st.session_state.pdb_text = None

if (
    st.session_state.pdb_text is None
    or st.session_state.get("loaded_id") != pdb_id
    or st.sidebar.button("구조 데이터 다시 불러오기")
):

    try:

        with st.spinner("단백질 구조 불러오는 중..."):

            st.session_state.pdb_text = download_pdb(pdb_id)
            st.session_state.loaded_id = pdb_id

    except Exception as error:

        st.sidebar.error(str(error))
        st.session_state.pdb_text = None


pdb_text = st.session_state.pdb_text

st.markdown(
    '<div class="main-title">🧬 TNF-α & Antibody Analyzer</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    '수학적 원리를 활용한 단백질 결합 구조 분석 프로그램'
    '</div>',
    unsafe_allow_html=True
)

if pdb_text is None:
    st.warning("PDB 구조를 불러오지 못했습니다.")
    st.stop()


model = parse_pdb(pdb_text, pdb_id)

chain_ids = [chain.id for chain in model]

if len(chain_ids) < 2:
    st.error("분석할 단백질 체인이 부족합니다.")
    st.stop()


# 기본 체인 선택
if pdb_id == "4G3Y" and "C" in chain_ids:

    antigen_default = "C"

    if {"L", "H"}.issubset(set(chain_ids)):
        antibody_default = ["L", "H"]

    elif {"A", "B"}.issubset(set(chain_ids)):
        antibody_default = ["A", "B"]

    else:
        antibody_default = [
            c for c in chain_ids if c != "C"
        ][:1]

else:

    antigen_default = chain_ids[-1]

    antibody_default = [
        c for c in chain_ids if c != antigen_default
    ][:1]


st.sidebar.subheader("분석할 단백질 체인")

antigen_chain = st.sidebar.selectbox(
    "TNF-α 체인",
    chain_ids,
    index=chain_ids.index(antigen_default)
)

available_antibodies = [
    c for c in chain_ids if c != antigen_chain
]

default_antibodies = [
    c for c in antibody_default
    if c in available_antibodies
]

antibody_chains = st.sidebar.multiselect(
    "항체 체인",
    available_antibodies,
    default=default_antibodies
)

cutoff = st.sidebar.slider(
    "접촉 판정 거리 (Å)",
    2.0,
    10.0,
    5.0,
    0.5
)


# ==================================================
# 7. 메인 분석 메뉴
# ==================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "전체 대시보드",
    "1차 · 거리 분석",
    "2차 · 정적분 모형",
    "3차 · 미분 모형"
])


# ==================================================
# 전체 대시보드
# ==================================================

with tab1:

    st.subheader("단백질 결합 구조 분석")

    st.write(
        "TNF-α와 항체의 실제 3차원 구조를 활용하여 "
        "거리, 단면 넓이, 에너지 함수를 분석합니다."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "1차 분석",
        "원자 간 거리",
        "공간좌표"
    )

    col2.metric(
        "2차 분석",
        "단면 넓이",
        "정적분"
    )

    col3.metric(
        "3차 분석",
        "함수의 극솟값",
        "미분"
    )

    st.markdown("### 실제 단백질 3차원 구조")

    st.caption(
        "파란색: TNF-α / 주황색: 항체"
    )

    show_structure(
        pdb_text,
        antigen_chain,
        antibody_chains
    )

    st.markdown(
        f"[RCSB PDB에서 구조 확인하기]"
        f"(https://www.rcsb.org/structure/{pdb_id})"
    )


# ==================================================
# 1차: 원자 간 거리 분석
# ==================================================

with tab2:

    st.subheader(
        "1차 후속 탐구 · 원자 간 거리와 접촉 아미노산"
    )

    st.write(
        "단백질의 원자 좌표를 이용해 "
        "항원과 항체 사이의 거리를 계산합니다."
    )

    st.latex(
        r"d=\\sqrt{(x_2-x_1)^2+"
        r"(y_2-y_1)^2+(z_2-z_1)^2}"
    )

    if st.button(
        "원자 간 거리 계산하기",
        type="primary"
    ):

        if not antibody_chains:

            st.error("항체 체인을 선택하세요.")

        else:

            try:

                with st.spinner("거리 계산 중..."):

                    df, pair_count, min_distance = (
                        calculate_distances(
                            pdb_text,
                            pdb_id,
                            antigen_chain,
                            antibody_chains,
                            cutoff
                        )
                    )

                st.session_state.distance_result = {
                    "df": df,
                    "pairs": pair_count,
                    "min": min_distance,
                    "cutoff": cutoff,
                    "antigen": antigen_chain,
                    "antibodies": tuple(antibody_chains),
                    "pdb_id": pdb_id
                }

            except Exception as error:

                st.error(str(error))


    if "distance_result" in st.session_state:

        result = st.session_state.distance_result

        settings_match = (
            result["pdb_id"] == pdb_id
            and result["antigen"] == antigen_chain
            and result["antibodies"] == tuple(antibody_chains)
            and result["cutoff"] == cutoff
        )

        if not settings_match:

            st.warning("설정이 변경되었습니다. 다시 계산하세요.")

        else:

            df = result["df"]

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "접촉 원자쌍",
                f"{result['pairs']:,}개"
            )

            c2.metric(
                "접촉 아미노산 쌍",
                f"{len(df):,}쌍"
            )

            c3.metric(
                "최소 거리",
                f"{result['min']:.2f} Å"
                if np.isfinite(result["min"])
                else "없음"
            )

            st.markdown("### 접촉 아미노산 목록")

            if df.empty:

                st.info(
                    "현재 설정한 거리 내에서 "
                    "접촉하는 원자 쌍이 없습니다."
                )

            else:

                st.dataframe(
                    df.head(100).style.format({
                        "최소 거리(Å)": "{:.2f}"
                    }),
                    use_container_width=True,
                    hide_index=True
                )

                pivot = df.pivot(
                    index="TNF-α 아미노산",
                    columns="항체 아미노산",
                    values="최소 거리(Å)"
                )

                fig = px.imshow(
                    pivot,
                    aspect="auto",
                    color_continuous_scale="Viridis_r",
                    labels={
                        "x": "항체 아미노산",
                        "y": "TNF-α 아미노산",
                        "color": "최소 거리(Å)"
                    },
                    title="아미노산 간 거리 히트맵"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.download_button(
                    "결과 CSV 저장",
                    df.to_csv(
                        index=False,
                        encoding="utf-8-sig"
                    ),
                    file_name="TNF_antibody_contacts.csv"
                )

    st.info(
        "주의: 설정한 거리 이내의 원자 쌍은 접촉 후보입니다. "
        "접촉 자체가 화학적 결합을 의미하는 것은 아닙니다."
    )


# ==================================================
# 2차: 정적분을 활용한 단면 넓이 분석
# ==================================================

with tab3:

    st.subheader(
        "2차 후속 탐구 · 정적분을 이용한 단면 넓이 분석"
    )

    st.write(
        "단백질의 복잡한 표면을 포물선 형태의 "
        "2차원 단면으로 단순화하여 넓이를 비교합니다."
    )

    st.warning(
        "이 단계는 실제 단백질 표면적이 아닌 "
        "정적분 원리를 이해하기 위한 가상 모형입니다."
    )

    st.latex(
        r"f(x)=ax(L-x)"
    )

    st.latex(
        r"A=\\int_0^L ax(L-x)\\,dx"
        r"=\\frac{aL^3}{6}"
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        length = st.slider(
            "단면 길이 L (Å)",
            2.0,
            12.0,
            8.0,
            0.5
        )

    with c2:

        a = st.slider(
            "함수 계수 a",
            0.01,
            0.20,
            0.08,
            0.01
        )

    with c3:

        ratio = st.slider(
            "결합 후 남은 넓이 비율",
            0.1,
            1.0,
            0.65,
            0.05
        )

    x = np.linspace(0, length, 400)

    before = a * x * (length - x)

    after = ratio * before

    area_before = a * length**3 / 6

    area_after = ratio * area_before

    difference = area_before - area_after

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x,
            y=before,
            fill="tozeroy",
            name="결합 전",
            mode="lines"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=x,
            y=after,
            fill="tozeroy",
            name="결합 후 가정",
            mode="lines"
        )
    )

    fig.update_layout(
        title="정적분을 통한 단면 넓이 변화",
        xaxis_title="위치 x (Å)",
        yaxis_title="높이 f(x) (Å)",
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "결합 전 넓이",
        f"{area_before:.2f} Å²"
    )

    c2.metric(
        "결합 후 넓이",
        f"{area_after:.2f} Å²"
    )

    c3.metric(
        "넓이 감소",
        f"{difference:.2f} Å²",
        f"{(1-ratio)*100:.0f}%"
    )

    st.caption(
        "결합 후 남은 비율은 사용자가 설정한 가정값입니다. "
        "실제 단백질의 표면적 측정값은 아닙니다."
    )


# ==================================================
# 3차: 미분과 함수의 극솟값 분석
# ==================================================

with tab4:

    st.subheader(
        "3차 후속 탐구 · 미분을 활용한 에너지 함수 분석"
    )

    st.write(
        "원자 간 거리에 따라 에너지가 변하는 모습을 "
        "이차함수로 단순화하여 분석합니다."
    )

    st.warning(
        "실제 단백질의 에너지를 계산하는 것이 아니라 "
        "거리와 함수의 극솟값 관계를 살펴보는 교육용 모형입니다."
    )

    st.latex(
        r"E(r)=k(r-r_0)^2"
    )

    st.latex(
        r"E'(r)=2k(r-r_0)"
    )

    c1, c2 = st.columns(2)

    with c1:

        r0 = st.slider(
            "모형의 평형 거리 r₀ (Å)",
            2.0,
            8.0,
            4.0,
            0.1
        )

    with c2:

        k = st.slider(
            "함수 계수 k",
            0.1,
            3.0,
            0.8,
            0.1
        )

    r = np.linspace(
        max(0, r0 - 3),
        r0 + 3,
        400
    )

    energy = k * (r - r0)**2

    derivative = 2 * k * (r - r0)

    # 에너지 함수 그래프

    fig1 = go.Figure()

    fig1.add_trace(
        go.Scatter(
            x=r,
            y=energy,
            mode="lines",
            name="E(r)"
        )
    )

    fig1.add_vline(
        x=r0,
        line_dash="dash",
        annotation_text="극솟값"
    )

    fig1.update_layout(
        title="거리와 에너지 함수의 관계",
        xaxis_title="원자 간 거리 r (Å)",
        yaxis_title="상대적 에너지",
        height=400
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )

    # 도함수 그래프

    fig2 = go.Figure()

    fig2.add_trace(
        go.Scatter(
            x=r,
            y=derivative,
            mode="lines",
            name="E'(r)"
        )
    )

    fig2.add_hline(
        y=0,
        line_dash="dash"
    )

    fig2.add_vline(
        x=r0,
        line_dash="dash"
    )

    fig2.update_layout(
        title="도함수의 부호 변화",
        xaxis_title="원자 간 거리 r (Å)",
        yaxis_title="에너지 변화율",
        height=350
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "극솟값 위치",
        f"{r0:.2f} Å"
    )

    c2.metric(
        "극솟값",
        "0"
    )

    c3.metric(
        "도함수 값",
        "0"
    )

    st.markdown("### 수학적 해석")

    st.write(
        f"거리 r이 {r0:.1f} Å보다 작을 때 "
        "도함수는 음수이므로 함수는 감소합니다."
    )

    st.write(
        f"거리 r이 {r0:.1f} Å보다 클 때 "
        "도함수는 양수이므로 함수는 증가합니다."
    )

    st.success(
        f"따라서 이 수학적 모형에서는 "
        f"r = {r0:.1f} Å에서 극솟값을 갖습니다."
    )


# ==================================================
# 프로그램 마무리
# ==================================================

st.markdown("---")

st.caption(
    "TNF-α & Antibody Analyzer | "
    "공개 단백질 구조를 활용한 교육용 수학 분석 프로그램"
)
