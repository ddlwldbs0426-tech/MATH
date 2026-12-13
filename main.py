
import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
from io import StringIO
from Bio.PDB import PDBParser
from scipy.spatial.distance import cdist

# ==========================================
# 1. 기본 화면 설정
# ==========================================

st.set_page_config(
    page_title="TNF-α Antibody Evaluation",
    page_icon="🧬",
    layout="wide"
)

st.markdown("""
<style>
.block-container {
    padding-top: 1.4rem;
    padding-bottom: 2rem;
}
div[data-testid="stMetric"] {
    background: #F5F8FC;
    border: 1px solid #E5EAF1;
    padding: 12px 14px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.title("TNF-α Antibody Evaluation System")
st.caption(
    "Infliximab · PDB 4G3Y · "
    "Structure / Binding / Biological Activity / Inflammation"
)

st.info(
    "교육용 가상 평가 프로그램입니다. "
    "3차원 구조는 공개 PDB 자료를 사용하며, "
    "결합 및 염증 반응은 설정한 가정값을 이용해 계산합니다."
)

# ==========================================
# 2. PDB 구조 데이터 불러오기
# ==========================================

PDB_URL = "https://files.rcsb.org/download/4G3Y.pdb"


@st.cache_data(show_spinner=False)
def load_pdb():

    response = requests.get(PDB_URL, timeout=35)
    response.raise_for_status()

    pdb_text = response.text

    if "ATOM" not in pdb_text:
        raise ValueError("PDB 원자 좌표를 찾을 수 없습니다.")

    return pdb_text


@st.cache_data(show_spinner=False)
def analyze_structure(pdb_text):

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(
        "4G3Y",
        StringIO(pdb_text)
    )

    model = structure[0]
    available = list(model.child_dict.keys())

    # PDB 체인 확인
    if all(x in model for x in ["L", "H", "C"]):
        light_chain = "L"
        heavy_chain = "H"
        tnf_chain = "C"

    elif all(x in model for x in ["A", "B", "C"]):
        light_chain = "A"
        heavy_chain = "B"
        tnf_chain = "C"

    else:
        raise ValueError(
            f"예상한 체인을 찾지 못했습니다. "
            f"확인된 체인: {available}"
        )

    def get_atoms(chain_ids):

        coords = []
        labels = []

        for chain_id in chain_ids:

            for residue in model[chain_id]:

                if residue.id[0] != " ":
                    continue

                for atom in residue:

                    if atom.element in ["H", "D"]:
                        continue

                    coords.append(atom.coord)

                    labels.append(
                        f"{chain_id}:{residue.resname}{residue.id[1]}"
                    )

        return np.array(coords), labels

    tnf_coords, tnf_labels = get_atoms([tnf_chain])

    fab_coords, fab_labels = get_atoms(
        [light_chain, heavy_chain]
    )

    if len(tnf_coords) == 0 or len(fab_coords) == 0:
        raise ValueError("원자 좌표가 비어 있습니다.")

    # 원자 간 거리 계산
    distances = cdist(tnf_coords, fab_coords)

    min_distance = float(np.min(distances))

    # 5 Å 이내 접촉 원자 쌍
    i_idx, j_idx = np.where(distances <= 5.0)

    residue_pairs = set()
    tnf_interface = set()
    fab_interface = set()

    for i, j in zip(i_idx, j_idx):

        residue_pairs.add(
            (tnf_labels[i], fab_labels[j])
        )

        tnf_interface.add(tnf_labels[i])
        fab_interface.add(fab_labels[j])

    return {
        "min_distance": min_distance,
        "contact_pairs": len(residue_pairs),
        "tnf_residues": len(tnf_interface),
        "fab_residues": len(fab_interface),
        "chains": {
            "light": light_chain,
            "heavy": heavy_chain,
            "tnf": tnf_chain
        }
    }


# ==========================================
# 3. 3차원 구조 시각화
# ==========================================

def create_3d_view(pdb_text, analysis):

    import py3Dmol

    chains = analysis["chains"]

    view = py3Dmol.view(
        width=900,
        height=550
    )

    view.addModel(pdb_text, "pdb")

    # TNF-α
    view.setStyle(
        {"chain": chains["tnf"]},
        {"cartoon": {"color": "#4389C8"}}
    )

    # Fab 경쇄
    view.setStyle(
        {"chain": chains["light"]},
        {"cartoon": {"color": "#E6B84A"}}
    )

    # Fab 중쇄
    view.setStyle(
        {"chain": chains["heavy"]},
        {"cartoon": {"color": "#E58A62"}}
    )

    view.setBackgroundColor("#FFFFFF")
    view.zoomTo()

    return view._make_html()


# ==========================================
# 4. 사이드바 - 시뮬레이션 조건
# ==========================================

st.sidebar.header("시뮬레이션 조건")

st.sidebar.caption(
    "아래 수치는 실제 측정값이 아닌 가정값입니다."
)

antibody_conc = st.sidebar.slider(
    "항체 농도 (nM)",
    0.1, 100.0, 10.0, 0.1
)

kon = st.sidebar.number_input(
    "결합 속도 상수 kon",
    min_value=0.0001,
    max_value=2.0,
    value=0.0200,
    step=0.001,
    format="%.4f"
)

koff = st.sidebar.number_input(
    "해리 속도 상수 koff",
    min_value=0.0001,
    max_value=2.0,
    value=0.0500,
    step=0.001,
    format="%.4f"
)

emax = st.sidebar.slider(
    "최대 중화 효과 Emax",
    0.0, 1.0, 0.90, 0.05
)

kout = st.sidebar.slider(
    "염증 지표 반응 속도 kout",
    0.01, 1.0, 0.12, 0.01
)

analysis_hours = st.sidebar.slider(
    "분석 시간",
    12, 240, 72, 12
)

ec50 = st.sidebar.number_input(
    "가정한 EC50 (nM)",
    min_value=0.01,
    max_value=200.0,
    value=8.0,
    step=0.5
)

hill_n = st.sidebar.number_input(
    "Hill 계수",
    min_value=0.2,
    max_value=4.0,
    value=1.0,
    step=0.1
)


# ==========================================
# 5. 미분방정식 수치 계산
# ==========================================

dt = 0.05

time = np.arange(
    0,
    analysis_hours + dt,
    dt
)

# 항체 결합률
theta = np.zeros_like(time)

# 상대 염증 지표
response = np.zeros_like(time)

theta[0] = 0.0
response[0] = 1.0

for i in range(len(time) - 1):

    # 항체 결합률 변화
    dtheta_dt = (
        kon * antibody_conc * (1 - theta[i])
        - koff * theta[i]
    )

    theta_next = theta[i] + dtheta_dt * dt

    theta[i + 1] = np.clip(
        theta_next,
        0.0,
        1.0
    )

    # 염증 지표 변화
    dresponse_dt = kout * (
        1 - emax * theta[i] - response[i]
    )

    response_next = (
        response[i] + dresponse_dt * dt
    )

    response[i + 1] = max(
        0.0,
        response_next
    )


# ==========================================
# 6. 계산 결과
# ==========================================

KD = koff / kon

equilibrium_binding = (
    kon * antibody_conc
) / (
    kon * antibody_conc + koff
)

final_response = response[-1]

reduction = (
    1 - final_response
) * 100

dresponse = kout * (
    1 - emax * theta - response
)

fastest_idx = np.argmin(dresponse)

fastest_time = time[fastest_idx]
fastest_rate = dresponse[fastest_idx]


# ==========================================
# 7. 농도-반응 함수
# ==========================================

concentrations = np.logspace(
    -2,
    2.5,
    180
)

dose_effect = (
    emax * concentrations**hill_n
) / (
    ec50**hill_n + concentrations**hill_n
)

current_effect = (
    emax * antibody_conc**hill_n
) / (
    ec50**hill_n + antibody_conc**hill_n
)


# ==========================================
# 8. 탭 구성
# ==========================================

tabs = st.tabs([
    "종합 대시보드",
    "① 3D 구조 평가",
    "② 결합 특성 평가",
    "③ 생물학적 활성",
    "④ 시간별 염증 반응",
    "⑤ 품질 자료 평가"
])


# ==========================================
# TAB 1. 종합 대시보드
# ==========================================

with tabs[0]:

    st.subheader("항체 평가 요약")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "항체 농도",
        f"{antibody_conc:.1f} nM"
    )

    c2.metric(
        "최종 결합률",
        f"{theta[-1] * 100:.1f}%"
    )

    c3.metric(
        "최종 염증 지표",
        f"{final_response * 100:.1f}%"
    )

    c4.metric(
        "염증 지표 감소율",
        f"{reduction:.1f}%"
    )

    st.markdown("### 평가 영역")

    status = pd.DataFrame([
        ["3D 구조", "PDB 구조 자료 분석"],
        ["결합 특성", "가정값 기반 계산"],
        ["생물학적 활성", "가정값 기반 모델"],
        ["염증 반응", "미분방정식 시뮬레이션"],
        ["순도 및 안정성", "실험 자료 입력 필요"],
        ["면역원성", "별도 시험 자료 필요"]
    ], columns=["평가 영역", "평가 방식"])

    st.dataframe(
        status,
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "이 프로그램은 실제 의약품의 임상적 효능이나 "
        "품질 적합성을 판정하지 않습니다."
    )

    st.markdown("### 현재 모델 결과")

    st.write(
        f"현재 설정에서 항체의 최종 결합률은 "
        f"{theta[-1] * 100:.1f}%로 계산되었습니다. "
        f"염증 지표는 초기값을 100으로 설정했을 때 "
        f"최종 {final_response * 100:.1f}로 나타났습니다."
    )

    st.write(
        f"염증 지표의 가장 빠른 감소 시점은 "
        f"약 {fastest_time:.1f}시간입니다."
    )


# ==========================================
# TAB 2. 3D 구조 평가
# ==========================================

with tabs[1]:

    st.subheader("인플릭시맙 Fab - TNF-α 구조 분석")

    st.write(
        "PDB 4G3Y에 등록된 실제 단백질 복합체 구조입니다."
    )

    try:

        with st.spinner("3차원 구조를 불러오는 중..."):

            pdb_text = load_pdb()

            structure_result = analyze_structure(
                pdb_text
            )

        html = create_3d_view(
            pdb_text,
            structure_result
        )

        components.html(
            html,
            height=570,
            scrolling=False
        )

        st.markdown(
            """
            <span style="color:#4389C8;">● TNF-α</span>
            &nbsp;&nbsp;
            <span style="color:#E6B84A;">● Fab 경쇄</span>
            &nbsp;&nbsp;
            <span style="color:#E58A62;">● Fab 중쇄</span>
            """,
            unsafe_allow_html=True
        )

        a, b, c, d = st.columns(4)

        a.metric(
            "최소 원자 간 거리",
            f"{structure_result['min_distance']:.2f} Å"
        )

        b.metric(
            "5 Å 이내 잔기 쌍",
            structure_result["contact_pairs"]
        )

        c.metric(
            "TNF-α 접촉 잔기",
            structure_result["tnf_residues"]
        )

        d.metric(
            "Fab 접촉 잔기",
            structure_result["fab_residues"]
        )

        st.caption(
            "5 Å 이내 접촉은 구조적 근접성을 나타내는 기준이며, "
            "결합 친화도 자체를 의미하지는 않습니다."
        )

    except Exception as error:

        st.error(
            "3차원 구조를 불러오거나 분석하지 못했습니다."
        )

        st.code(str(error))

        st.write(
            "인터넷 연결과 requirements.txt의 "
            "py3Dmol 및 biopython 설치 여부를 확인하세요."
        )


# ==========================================
# TAB 3. 결합 특성 평가
# ==========================================

with tabs[2]:

    st.subheader("항원-항체 결합 특성")

    a, b, c = st.columns(3)

    a.metric(
        "평형 해리 상수 KD",
        f"{KD:.3f} nM"
    )

    b.metric(
        "이론적 평형 결합률",
        f"{equilibrium_binding * 100:.1f}%"
    )

    c.metric(
        "현재 결합률",
        f"{theta[-1] * 100:.1f}%"
    )

    st.latex(
        r"K_D = \frac{k_{off}}{k_{on}}"
    )

    st.latex(
        r"\frac{d\theta}{dt}"
        r"=k_{on}[Ab](1-\theta)-k_{off}\theta"
    )

    st.write(
        "KD는 결합과 해리의 균형을 나타내는 값입니다. "
        "일반적으로 KD가 작을수록 높은 결합 친화도를 의미합니다."
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(
        time,
        theta * 100,
        linewidth=2.5,
        label="Binding occupancy"
    )

    ax.axhline(
        equilibrium_binding * 100,
        linestyle="--",
        label="Equilibrium"
    )

    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Binding (%)")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.25)
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)


# ==========================================
# TAB 4. 생물학적 활성 평가
# ==========================================

with tabs[3]:

    st.subheader("농도에 따른 중화 효과")

    st.latex(
        r"E(C)=\frac{E_{max}C^n}{EC_{50}^n+C^n}"
    )

    a, b, c = st.columns(3)

    a.metric(
        "최대 효과 Emax",
        f"{emax * 100:.0f}%"
    )

    b.metric(
        "EC50",
        f"{ec50:.2f} nM"
    )

    c.metric(
        "현재 농도 효과",
        f"{current_effect * 100:.1f}%"
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(
        concentrations,
        dose_effect * 100,
        linewidth=2.5
    )

    ax.axvline(
        antibody_conc,
        linestyle="--",
        label="Current concentration"
    )

    ax.set_xscale("log")
    ax.set_xlabel("Antibody concentration (nM)")
    ax.set_ylabel("Modelled effect (%)")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.25)
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    st.write(
        "EC50는 이 모델에서 최대 효과의 절반에 해당하는 "
        "효과를 나타내는 농도 매개변수입니다. "
        "KD와 EC50는 서로 다른 개념입니다."
    )


# ==========================================
# TAB 5. 시간별 염증 반응 분석
# ==========================================

with tabs[4]:

    st.subheader("항체 작용에 따른 염증 지표 변화")

    st.latex(
        r"\frac{dR}{dt}"
        r"=k_{out}(1-E_{max}\theta(t)-R(t))"
    )

    a, b, c = st.columns(3)

    a.metric(
        "최종 염증 지표",
        f"{final_response * 100:.1f}%"
    )

    b.metric(
        "초기 대비 감소율",
        f"{reduction:.1f}%"
    )

    c.metric(
        "가장 빠른 감소 시점",
        f"{fastest_time:.1f} h"
    )

    # 결합률과 염증 지표
    fig, ax1 = plt.subplots(figsize=(9, 4))

    ax1.plot(
        time,
        theta * 100,
        linewidth=2.5,
        label="TNF-α binding (%)"
    )

    ax1.set_xlabel("Time (hours)")
    ax1.set_ylabel("Binding (%)")
    ax1.set_ylim(0, 105)
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()

    ax2.plot(
        time,
        response * 100,
        linewidth=2.5,
        label="Inflammation (%)"
    )

    ax2.set_ylabel("Relative inflammation (%)")
    ax2.set_ylim(0, 105)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="center right"
    )

    st.pyplot(fig)
    plt.close(fig)

    # 도함수 그래프
    fig, ax = plt.subplots(figsize=(9, 3.5))

    ax.plot(
        time,
        dresponse,
        linewidth=2.2
    )

    ax.axhline(
        0,
        linestyle="--"
    )

    ax.scatter(
        fastest_time,
        fastest_rate
    )

    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("dR/dt")
    ax.set_title("Inflammation change rate")
    ax.grid(alpha=0.25)

    st.pyplot(fig)
    plt.close(fig)

    st.write(
        f"가장 빠른 감소 시점은 {fastest_time:.1f}시간이며, "
        f"이때 도함수는 {fastest_rate:.4f}입니다."
    )

    st.write(
        "도함수가 음수이면 염증 지표가 감소하고, "
        "0에 가까워지면 감소 속도가 완만해지는 것으로 해석합니다."
    )

    # CSV 저장
    output = pd.DataFrame({
        "Time": time,
        "Binding": theta,
        "Inflammation": response,
        "Derivative": dresponse
    })

    st.download_button(
        "시간별 계산 데이터 CSV 다운로드",
        data=output.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="TNF_response.csv",
        mime="text/csv"
    )


# ==========================================
# TAB 6. 품질 자료 평가
# ==========================================

with tabs[5]:

    st.subheader("바이오의약품 품질 자료 기록")

    st.caption(
        "실제 측정한 자료가 있을 때만 입력하세요."
    )

    col1, col2 = st.columns(2)

    with col1:

        purity_available = st.checkbox(
            "순도 시험 자료 있음"
        )

        purity = st.number_input(
            "순도 (%)",
            0.0,
            100.0,
            99.0,
            disabled=not purity_available
        )

        aggregate_available = st.checkbox(
            "응집체 시험 자료 있음"
        )

        aggregate = st.number_input(
            "응집체 비율 (%)",
            0.0,
            100.0,
            1.0,
            disabled=not aggregate_available
        )

    with col2:

        stability_available = st.checkbox(
            "안정성 시험 자료 있음"
        )

        stability = st.number_input(
            "시험 후 잔존 활성 (%)",
            0.0,
            200.0,
            95.0,
            disabled=not stability_available
        )

        potency_available = st.checkbox(
            "생물학적 활성 시험 자료 있음"
        )

        potency = st.number_input(
            "상대 생물학적 활성 (%)",
            0.0,
            200.0,
            100.0,
            disabled=not potency_available
        )

    st.markdown("### 면역원성 평가 자료")

    immunogenicity = st.selectbox(
        "자료 확보 상태",
        [
            "자료 없음",
            "평가 계획만 수립됨",
            "실험 자료 확보 - 별도 해석 필요"
        ]
    )

    quality_data = [
        [
            "순도",
            f"{purity:.1f}%" if purity_available else "자료 없음"
        ],
        [
            "응집체 비율",
            f"{aggregate:.1f}%" if aggregate_available else "자료 없음"
        ],
        [
            "안정성",
            f"{stability:.1f}%" if stability_available else "자료 없음"
        ],
        [
            "상대 활성",
            f"{potency:.1f}%" if potency_available else "자료 없음"
        ],
        [
            "면역원성",
            immunogenicity
        ]
    ]

    st.dataframe(
        pd.DataFrame(
            quality_data,
            columns=["품질 항목", "기록된 자료"]
        ),
        use_container_width=True,
        hide_index=True
    )

    entered = sum([
        purity_available,
        aggregate_available,
        stability_available,
        potency_available,
        immunogenicity != "자료 없음"
    ])

    st.metric(
        "자료가 기록된 항목",
        f"{entered}/5"
    )

    st.warning(
        "실제 시험 기준과 측정 자료가 없으므로 "
        "이 영역은 품질 적합성을 판정하지 않습니다."
    )


# ==========================================
# 9. 하단 안내
# ==========================================

st.divider()

st.caption(
    "구조 출처: RCSB Protein Data Bank, PDB 4G3Y."
)

st.caption(
    "본 프로그램은 단순화된 1:1 결합 및 반응 모델을 사용합니다. "
    "실제 TNF-α 삼량체 구조와 체내 분포, 제거, "
    "면역 반응 등을 모두 반영하지는 않습니다."
)
