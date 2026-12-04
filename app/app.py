import streamlit as st
import hashlib
import plotly.express as px
import pandas as pd

from PIL import Image, ImageDraw, ImageFont
from utils.api import detect_image, detect_video, check_api_health


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="RoadWatch | AI Road Intelligence",
    page_icon="🚧",
    layout="wide",
    initial_sidebar_state="expanded"
)

from utils.backend import ensure_backend
if not ensure_backend():
    st.error("The detection backend failed to start. Check the app logs.")
    st.stop()


# ==========================================================
# CONSTANTS
# ==========================================================

DAMAGE_CLASSES = {
    "D00": "Longitudinal Crack",
    "D10": "Transverse Crack",
    "D20": "Alligator Crack",
    "D40": "Pothole"
}

CLASS_COLORS = {
    "D00": "#38BDF8",
    "D10": "#A78BFA",
    "D20": "#FBBF24",
    "D40": "#F87171"
}


# ==========================================================
# SESSION STATE
# ==========================================================

if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "last_image" not in st.session_state:
    st.session_state.last_image = None

if "video_result" not in st.session_state:
    st.session_state.video_result = None

if "last_image_signature" not in st.session_state:
    st.session_state.last_image_signature = None

if "navigation_page" not in st.session_state:
    st.session_state.navigation_page = "Home"


# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --rw-bg: #0B1120;
    --rw-panel: #111827;
    --rw-panel-raised: #172338;
    --rw-border: #263247;
    --rw-text: #F1F5F9;
    --rw-muted: #94A3B8;
    --rw-accent: #38BDF8;
    --rw-accent-strong: #0284C7;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 80% 0%, rgba(14, 116, 144, 0.10), transparent 28rem),
        var(--rw-bg);
    color: var(--rw-text);
}

.block-container {
    max-width: 1500px;
    padding: 2.2rem 3rem 3rem;
}

[data-testid="stHeader"] {
    background: rgba(11, 17, 32, 0.92);
}

[data-testid="stSidebar"] {
    background: #101827;
    border-right: 1px solid var(--rw-border);
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.4rem;
}

[data-testid="stSidebar"] h1 {
    color: var(--rw-accent);
    font-weight: 800;
    letter-spacing: -0.7px;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #AAB7C8;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 0.45rem;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    border-radius: 10px;
    padding: 0.45rem 0.6rem;
    transition: background 150ms ease;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: rgba(56, 189, 248, 0.09);
}

h1, h2, h3 {
    color: #F8FAFC;
    letter-spacing: -0.65px;
}

h1 { font-weight: 800; }
h2, h3 { font-weight: 700; }

p, label, .stCaption {
    color: #CBD5E1;
}

.section-title {
    font-size: clamp(1.65rem, 2.2vw, 2.15rem);
    font-weight: 800;
    color: #F8FAFC;
    letter-spacing: -0.8px;
    margin-bottom: 0.45rem;
}

.section-subtitle {
    color: var(--rw-muted);
    font-size: 0.95rem;
    margin-bottom: 1.5rem;
    line-height: 1.6;
}

.metric-card {
    background: linear-gradient(145deg, #19263B 0%, #111827 100%);
    border: 1px solid var(--rw-border);
    border-radius: 16px;
    padding: 1.25rem 1.35rem;
    min-height: 145px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.12);
    transition: transform 160ms ease, border-color 160ms ease, box-shadow 160ms ease;
}

.metric-card:hover {
    transform: translateY(-3px);
    border-color: #3B5875;
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.2);
}

.metric-label {
    color: #A7B5C8;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.45px;
    margin-top: 0.55rem;
}

.metric-value {
    color: #F8FAFC;
    font-size: clamp(1.7rem, 2.2vw, 2.1rem);
    font-weight: 800;
    margin-top: 0.35rem;
    letter-spacing: -0.8px;
}

.metric-icon {
    font-size: 1.45rem;
}

div[data-testid="stFileUploader"] {
    background: rgba(17, 24, 39, 0.78);
    border: 1px dashed #456078;
    border-radius: 14px;
    padding: 1rem;
    transition: border-color 150ms ease, background 150ms ease;
}

div[data-testid="stFileUploader"]:hover {
    border-color: var(--rw-accent);
    background: rgba(23, 35, 56, 0.9);
}

.stButton > button,
.stDownloadButton > button {
    min-height: 2.75rem;
    border: 1px solid #176A96;
    border-radius: 10px;
    background: linear-gradient(135deg, #0284C7, #0369A1);
    color: #FFFFFF;
    font-weight: 700;
    transition: transform 150ms ease, box-shadow 150ms ease, filter 150ms ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    color: #FFFFFF;
    border-color: #38BDF8;
    filter: brightness(1.08);
    transform: translateY(-1px);
    box-shadow: 0 7px 18px rgba(2, 132, 199, 0.2);
}

.stButton > button:focus,
.stDownloadButton > button:focus {
    box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.24);
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #172338, #111827);
    border: 1px solid var(--rw-border);
    border-radius: 14px;
    padding: 1rem 1.15rem;
}

div[data-testid="stMetric"] label {
    color: #A7B5C8;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #F8FAFC;
    font-weight: 800;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
    border: 1px solid rgba(71, 85, 105, 0.55);
}

div[data-testid="stExpander"] {
    border: 1px solid var(--rw-border);
    border-radius: 12px;
    background: rgba(17, 24, 39, 0.55);
}

div[data-testid="stDataFrame"] {
    border: 1px solid var(--rw-border);
    border-radius: 12px;
    overflow: hidden;
}

.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #0284C7, #38BDF8);
}

hr {
    border-color: var(--rw-border);
    margin-top: 1.5rem;
    margin-bottom: 1.5rem;
}

.detection-card {
    background-color: var(--rw-panel);
    border: 1px solid var(--rw-border);
    border-radius: 12px;
    padding: 18px;
    margin-bottom: 12px;
}

.hero-panel {
    background:
        radial-gradient(circle at 85% 20%, rgba(56, 189, 248, 0.20), transparent 24rem),
        linear-gradient(135deg, #172338 0%, #101827 65%, #0B1120 100%);
    border: 1px solid #2B405B;
    border-radius: 24px;
    padding: clamp(2rem, 5vw, 4.5rem);
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.22);
}

.hero-eyebrow {
    color: #7DD3FC;
    font-size: 0.78rem;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 1rem;
}

.hero-title {
    color: #F8FAFC;
    font-size: clamp(2.4rem, 5vw, 4.3rem);
    font-weight: 800;
    line-height: 1.05;
    letter-spacing: -2px;
    margin: 0 0 1.1rem 0;
}

.hero-copy {
    color: #B8C5D6;
    font-size: clamp(1rem, 1.5vw, 1.15rem);
    line-height: 1.75;
    max-width: 720px;
}

.info-tile {
    height: 100%;
    min-height: 150px;
    padding: 1.25rem;
    border: 1px solid #263247;
    border-radius: 16px;
    background: linear-gradient(145deg, #172338, #111827);
}

.info-tile-title {
    color: #F8FAFC;
    font-weight: 750;
    font-size: 1.05rem;
    margin: 0.65rem 0 0.4rem;
}

.info-tile-copy {
    color: #94A3B8;
    font-size: 0.88rem;
    line-height: 1.55;
}

.class-chip {
    border: 1px solid #263247;
    border-radius: 14px;
    background: #111827;
    padding: 1rem;
    min-height: 125px;
}

/* Keep the dashboard usable on laptop and tablet-sized screens. */
@media (max-width: 1100px) {
    .block-container {
        padding-left: 1.6rem;
        padding-right: 1.6rem;
    }
}

@media (max-width: 700px) {
    .block-container {
        padding: 1.2rem 1rem 2rem;
    }

    .metric-card {
        min-height: 125px;
        padding: 1rem;
    }

    h1 {
        font-size: 1.7rem !important;
    }

    h2 {
        font-size: 1.4rem !important;
    }
}
</style>
""", unsafe_allow_html=True)


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def metric_card(icon, label, value, description):

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-icon">{icon}</div>
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div style="color:#64748B;font-size:11px;margin-top:5px;">
            {description}
        </div>
    </div>
    """, unsafe_allow_html=True)


def get_damage_name(code):

    return DAMAGE_CLASSES.get(code, code)


def draw_detections(image, detections):

    annotated = image.copy().convert("RGB")

    draw = ImageDraw.Draw(annotated)

    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()

    width, height = annotated.size

    for detection in detections:

        damage_class = detection.get("class", "Unknown")
        confidence = detection.get("confidence", 0)
        box = detection.get("box", [])

        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue

        try:
            x1, y1, x2, y2 = map(float, box)
        except (TypeError, ValueError):
            continue

        if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1:
            x1 *= width
            x2 *= width
            y1 *= height
            y2 *= height

        x1 = max(0, min(int(x1), width - 1))
        y1 = max(0, min(int(y1), height - 1))
        x2 = max(0, min(int(x2), width - 1))
        y2 = max(0, min(int(y2), height - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        color = CLASS_COLORS.get(damage_class, "#38BDF8")

        label = f"{damage_class} {confidence * 100:.1f}%"

        draw.rectangle(
            [x1, y1, x2, y2],
            outline=color,
            width=4
        )

        text_bbox = draw.textbbox(
            (x1, y1),
            label,
            font=font
        )

        text_height = text_bbox[3] - text_bbox[1]
        label_y = max(0, y1 - text_height - 8)

        draw.rectangle(
            [
                x1,
                label_y,
                text_bbox[2] + 6,
                label_y + text_height + 6
            ],
            fill=color
        )

        draw.text(
            (x1 + 3, label_y + 3),
            label,
            fill="#0B1120",
            font=font
        )

    return annotated


def get_analysis_totals():

    history = st.session_state.analysis_history

    total_images = len(history)

    total_damages = sum(
        item["total"]
        for item in history
    )

    total_potholes = sum(
        item["counts"].get("D40", 0)
        for item in history
    )

    class_totals = {
        code: 0 for code in DAMAGE_CLASSES
    }

    for item in history:

        for code, count in item["counts"].items():

            if code in class_totals:
                class_totals[code] += count

    return (
        total_images,
        total_damages,
        total_potholes,
        class_totals
    )


def calculate_counts(detections):

    counts = {
        code: 0 for code in DAMAGE_CLASSES
    }

    for detection in detections:

        code = detection.get("class", "Unknown")

        counts[code] = counts.get(code, 0) + 1

    return counts


# ==========================================================
# CHECK BACKEND STATUS
# ==========================================================

api_health = check_api_health()

backend_connected = api_health is not None

model_configured = (
    backend_connected
    and api_health.get("model_configured", False)
)


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.markdown("# 🚧 RoadWatch")

    st.caption("AI-POWERED ROAD INTELLIGENCE")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Home",
            "Dashboard",
            "Image Detection",
            "Video Detection",
            "Reports",
            "About & Model"
        ],
        label_visibility="visible",
        key="navigation_page"
    )

    st.divider()

    st.markdown("### SYSTEM STATUS")

    if backend_connected:
        st.markdown("🟢 **Backend:** Connected")
    else:
        st.markdown("🔴 **Backend:** Not connected")

    if model_configured:
        st.markdown("🟢 **AI Model:** Configured")
    elif backend_connected:
        st.markdown("🟡 **AI Model:** Not configured")
    else:
        st.markdown("⚪ **AI Model:** Unknown")

    st.divider()

    st.caption("RoadWatch v1.0")
    st.caption("Road Damage Intelligence Platform")


# ==========================================================
# HOME / LANDING PAGE
# ==========================================================

if page == "Home":

    st.markdown(
        """
        <div class="hero-panel">
            <div class="hero-eyebrow">AI-powered road intelligence</div>
            <div class="hero-title">Smarter Roads.<br>Safer Journeys.</div>
            <div class="hero-copy">
                RoadWatch uses computer vision to identify and classify
                road-surface damage from images and videos. Review detections,
                inspect confidence scores, and explore damage statistics
                through one simple interface.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")
    action_col1, action_col2, action_spacer = st.columns([1.35, 1.35, 3])

    with action_col1:
        if st.button(
            "🔍 Start Image Detection",
            type="primary",
            use_container_width=True,
            key="home_image_button"
        ):
            st.session_state.navigation_page = "Image Detection"
            st.rerun()

    with action_col2:
        if st.button(
            "🎥 Analyse a Video",
            use_container_width=True,
            key="home_video_button"
        ):
            st.session_state.navigation_page = "Video Detection"
            st.rerun()

    st.divider()

    st.markdown("## What RoadWatch Detects")
    st.markdown(
        '<div class="section-subtitle">'
        'The model classifies road damage into four categories.'
        '</div>',
        unsafe_allow_html=True
    )

    class_columns = st.columns(4)
    class_descriptions = {
        "D00": "Cracks running along the direction of the road.",
        "D10": "Cracks running across the direction of the road.",
        "D20": "Connected, interconnected cracking across the road surface.",
        "D40": "Potholes and localised road-surface cavities."
    }

    for column, (code, name) in zip(class_columns, DAMAGE_CLASSES.items()):
        color = CLASS_COLORS[code]
        with column:
            st.markdown(
                f"""
                <div class="class-chip" style="border-top:4px solid {color};">
                    <div style="color:{color};font-size:0.8rem;font-weight:800;letter-spacing:1px;">
                        {code}
                    </div>
                    <div class="info-tile-title">{name}</div>
                    <div class="info-tile-copy">{class_descriptions[code]}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.divider()

    st.markdown("## How It Works")
    step_columns = st.columns(3)
    workflow_steps = [
        ("01", "Upload", "Choose a road image or a supported video file."),
        ("02", "Analyse", "The RoadWatch API sends the media to the YOLOv8 detection model."),
        ("03", "Review", "Inspect annotated images, detected classes, confidence scores and reports.")
    ]

    for column, (number, title, description) in zip(step_columns, workflow_steps):
        with column:
            st.markdown(
                f"""
                <div class="info-tile">
                    <div style="color:#38BDF8;font-size:0.85rem;font-weight:800;letter-spacing:1px;">
                        STEP {number}
                    </div>
                    <div class="info-tile-title">{title}</div>
                    <div class="info-tile-copy">{description}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.divider()

    st.markdown("## RoadWatch at a Glance")
    overview_col1, overview_col2, overview_col3 = st.columns(3)

    with overview_col1:
        metric_card("🧠", "DETECTION MODEL", "YOLOv8s", "Road damage object detection")

    with overview_col2:
        metric_card("📐", "INPUT SIZE", "640 px", "Model input image dimension")

    with overview_col3:
        metric_card("🎯", "TEST mAP50", "38.07%", "Reported test-set performance")

    st.caption(
        "Model performance figures are reported from the project's test evaluation. "
        "Actual detections depend on image/video quality and road conditions."
    )


# ==========================================================
# DASHBOARD
# ==========================================================

elif page == "Dashboard":

    st.markdown(
        '<div class="section-title">RoadWatch Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Monitor, analyse and visualize road damage using artificial intelligence.'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    (
        total_images,
        total_damages,
        total_potholes,
        class_totals
    ) = get_analysis_totals()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "🖼️",
            "IMAGES ANALYSED",
            total_images,
            "Total images processed"
        )

    with col2:
        metric_card(
            "⚠️",
            "DAMAGE DETECTED",
            total_damages,
            "Total damage instances"
        )

    with col3:
        metric_card(
            "🕳️",
            "POTHOLES FOUND",
            total_potholes,
            "D40 classifications"
        )

    with col4:
        metric_card(
            "🎯",
            "MODEL MAP50",
            "38.07%",
            "Test dataset performance"
        )

    st.write("")

    left, right = st.columns(2)

    with left:

        st.markdown("### Damage Distribution")

        damage_data = pd.DataFrame({
            "Damage Type": [
                "Longitudinal Crack",
                "Transverse Crack",
                "Alligator Crack",
                "Pothole"
            ],
            "Count": [
                class_totals["D00"],
                class_totals["D10"],
                class_totals["D20"],
                class_totals["D40"]
            ]
        })

        if total_damages > 0:

            fig = px.pie(
                damage_data[damage_data["Count"] > 0],
                names="Damage Type",
                values="Count",
                hole=0.65,
                color="Damage Type",
                color_discrete_map={
                    DAMAGE_CLASSES[code]: CLASS_COLORS[code]
                    for code in DAMAGE_CLASSES
                }
            )

            fig.update_layout(
                paper_bgcolor="#0B1120",
                plot_bgcolor="#0B1120",
                font_color="#CBD5E1",
                margin=dict(t=20, b=20, l=10, r=10)
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.info("No analysis data available yet.")

    with right:

        st.markdown("### Damage Classification")

        bar_data = pd.DataFrame({
            "Class": ["D00", "D10", "D20", "D40"],
            "Damage": [
                class_totals["D00"],
                class_totals["D10"],
                class_totals["D20"],
                class_totals["D40"]
            ]
        })

        if total_damages > 0:
            fig = px.bar(
                bar_data,
                x="Class",
                y="Damage",
                text="Damage",
                color="Class",
                color_discrete_map=CLASS_COLORS
            )

            fig.update_layout(
                paper_bgcolor="#0B1120",
                plot_bgcolor="#111827",
                font_color="#CBD5E1",
                xaxis_title="Damage Category",
                yaxis_title="Detections",
                margin=dict(t=20, b=20, l=10, r=10),
                showlegend=False,
                yaxis=dict(
                    rangemode="tozero",
                    dtick=1,
                    gridcolor="#263247"
                )
            )

            fig.update_traces(
                textposition="outside",
                marker_line_width=0
            )

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(
                "No damage classifications to display yet. "
                "Analyse a road image to populate this chart."
            )

    st.divider()

    st.markdown("### About RoadWatch")

    st.write("""
    RoadWatch is an AI-powered road damage detection platform
    developed using YOLOv8 and computer vision.

    It identifies four categories of road damage:

    - **D00:** Longitudinal cracks
    - **D10:** Transverse cracks
    - **D20:** Alligator cracks
    - **D40:** Potholes
    """)


# ==========================================================
# IMAGE DETECTION
# ==========================================================

elif page == "Image Detection":

    st.markdown("## 🖼️ Road Damage Detection")
    st.caption(
        "Upload a road image to identify and classify road damage."
    )

    st.divider()

    uploaded_image = st.file_uploader(
        "Upload road image",
        type=["jpg", "jpeg", "png", "webp"],
        help="Supported formats: JPG, JPEG, PNG and WEBP",
        key="image_detection_uploader"
    )

    if uploaded_image:

        try:
            image_bytes = uploaded_image.getvalue()
            original_image = Image.open(uploaded_image).convert("RGB")
            image_signature = hashlib.sha256(image_bytes).hexdigest()
        except Exception:
            st.error("This image could not be opened. Please upload a valid image.")
            st.stop()

        if st.session_state.last_image_signature != image_signature:
            st.session_state.last_result = None
            st.session_state.last_image = None
            st.session_state.last_image_signature = image_signature

        st.markdown("### Image Preview")

        preview_col1, preview_col2 = st.columns([1, 1])

        with preview_col1:
            st.markdown("**Original image**")
            st.image(
                original_image,
                use_container_width=True
            )

        with preview_col2:
            st.markdown("**Analysis status**")

            if st.session_state.last_result is None:
                st.info(
                    "Your image is ready. Select Analyse Image to start detection."
                )
            else:
                st.success("A previous analysis is available below.")

            st.caption(
                f"File: {uploaded_image.name}  "
                f"•  {original_image.width} × {original_image.height} px"
            )

        st.write("")

        analyse_col, clear_col = st.columns([3, 1])

        with analyse_col:
            analyse_clicked = st.button(
                "🔍 Analyse Image",
                use_container_width=True,
                type="primary"
            )

        with clear_col:
            clear_clicked = st.button(
                "✕ Clear Results",
                use_container_width=True
            )

        if clear_clicked:
            st.session_state.last_result = None
            st.session_state.last_image = None
            st.rerun()

        if analyse_clicked:

            if not backend_connected:
                st.error("FastAPI backend is not running.")

            elif not model_configured:
                st.error("YOLO model is not configured.")

            else:
                with st.spinner("Analysing image with RoadWatch AI..."):
                    result = detect_image(uploaded_image)

                if result is not None:

                    detections = result.get("detections", [])
                    counts = calculate_counts(detections)

                    annotated_image = draw_detections(
                        original_image,
                        detections
                    )

                    st.session_state.last_result = {
                        "detections": detections,
                        "counts": counts,
                        "filename": uploaded_image.name,
                        "signature": image_signature
                    }

                    st.session_state.last_image = annotated_image

                    from datetime import datetime

                    st.session_state.analysis_history.append({
                        "filename": uploaded_image.name,
                        "total": len(detections),
                        "counts": counts.copy(),
                        "analysed_at": datetime.now().strftime("%d %b %Y, %I:%M %p")
                    })

                    st.success("Image analysis completed.")

                else:
                    st.error(
                        "The image could not be analysed. "
                        "Please check the backend connection and try again."
                    )

        # Display results only when a result exists.
        if st.session_state.last_result is not None:

            result = st.session_state.last_result
            detections = result.get("detections", [])
            counts = result.get("counts", {})

            st.divider()
            st.markdown("## Detection Results")

            total_damages = len(detections)
            detected_categories = sum(
                1 for count in counts.values() if count > 0
            )

            metric1, metric2, metric3 = st.columns(3)

            with metric1:
                st.metric("Total detections", total_damages)

            with metric2:
                st.metric("Damage categories", detected_categories)

            with metric3:
                average_confidence = (
                    sum(float(item.get("confidence", 0)) for item in detections)
                    / total_damages
                    if total_damages else 0
                )
                st.metric(
                    "Average confidence",
                    f"{average_confidence:.1%}" if total_damages else "—"
                )

            st.write("")

            # Original and annotated image comparison.
            st.markdown("### AI Detection Visualization")

            image_col1, image_col2 = st.columns(2)

            with image_col1:
                st.markdown("**Original**")
                st.image(
                    original_image,
                    use_container_width=True
                )

            with image_col2:
                st.markdown("**AI annotated output**")
                if st.session_state.last_image is not None:
                    st.image(
                        st.session_state.last_image,
                        use_container_width=True
                    )

            st.divider()
            st.markdown("### Damage Breakdown")

            breakdown_cols = st.columns(4)

            for column, code in zip(breakdown_cols, DAMAGE_CLASSES):

                count = counts.get(code, 0)
                color = CLASS_COLORS.get(code, "#38BDF8")

                with column:
                    st.markdown(
                        f"""
                        <div style="
                            background:#111827;
                            border:1px solid #263247;
                            border-top:4px solid {color};
                            border-radius:12px;
                            padding:14px;
                            min-height:118px;
                        ">
                            <div style="color:#94A3B8;font-size:12px;">
                                {code}
                            </div>
                            <div style="
                                color:#F8FAFC;
                                font-size:24px;
                                font-weight:800;
                                margin:5px 0;
                            ">{count}</div>
                            <div style="color:#CBD5E1;font-size:12px;">
                                {DAMAGE_CLASSES[code]}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            st.divider()
            st.markdown("### Detection Details")

            if detections:

                for index, detection in enumerate(detections, 1):

                    damage_class = detection.get("class", "Unknown")
                    confidence = float(detection.get("confidence", 0))
                    confidence = max(0.0, min(confidence, 1.0))
                    damage_name = get_damage_name(damage_class)
                    color = CLASS_COLORS.get(damage_class, "#38BDF8")
                    box = detection.get("box", [])

                    with st.container(border=True):

                        card_col1, card_col2 = st.columns([4, 1])

                        with card_col1:
                            st.markdown(
                                f"**Detection {index} · {damage_name}**"
                            )
                            st.caption(f"Class code: {damage_class}")

                        with card_col2:
                            st.markdown(
                                f"""
                                <div style="
                                    text-align:center;
                                    background:{color}22;
                                    color:{color};
                                    border:1px solid {color}66;
                                    border-radius:8px;
                                    padding:7px;
                                    font-weight:700;
                                ">{confidence:.1%}</div>
                                """,
                                unsafe_allow_html=True
                            )

                        st.progress(confidence, text="Model confidence")

                        if isinstance(box, (list, tuple)) and len(box) == 4:
                            st.caption(
                                "Bounding box: "
                                + ", ".join(f"{float(value):.1f}" for value in box)
                            )

            else:

                st.markdown(
                    """
                    <div style="
                        background:#111827;
                        border:1px solid #334155;
                        border-radius:14px;
                        padding:22px;
                    ">
                        <div style="font-size:28px;">🔎</div>
                        <div style="
                            color:#F8FAFC;
                            font-size:17px;
                            font-weight:700;
                            margin:8px 0;
                        ">No detections returned</div>
                        <div style="color:#94A3B8;font-size:13px;">
                            The model did not return any road-damage detections
                            for this image. This does not guarantee that the
                            road surface is free of damage.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # Download the annotated image.
            if st.session_state.last_image is not None:
                import io

                image_buffer = io.BytesIO()
                st.session_state.last_image.save(
                    image_buffer,
                    format="PNG"
                )

                st.download_button(
                    "📥 Download Annotated Image",
                    data=image_buffer.getvalue(),
                    file_name="roadwatch_annotated.png",
                    mime="image/png",
                    use_container_width=True
                )

    else:
        st.info("Upload an image to begin detection.")


# ==========================================================
# VIDEO DETECTION
# ==========================================================

elif page == "Video Detection":

    st.markdown("## 🎥 Road Damage Video Analysis")

    st.caption(
        "Upload a road video to detect potholes and cracks using YOLOv8."
    )

    st.divider()

    st.info(
        "The backend samples approximately 2 frames per second "
        "and processes videos up to 60 seconds long."
    )

    uploaded_video = st.file_uploader(
        "Upload road video",
        type=["mp4", "avi", "mov", "mkv"],
        help="Maximum file size: 50 MB"
    )

    if uploaded_video:

        video_bytes = uploaded_video.getvalue()
        video_signature = hashlib.sha256(video_bytes).hexdigest()
        video_size_mb = uploaded_video.size / (1024 * 1024)

        st.markdown("### Video Preview")

        video_meta_col1, video_meta_col2 = st.columns(2)
        with video_meta_col1:
            st.markdown(f"**File**  \n{uploaded_video.name}")
        with video_meta_col2:
            st.markdown(f"**File size**  \n{video_size_mb:.2f} MB")

        if uploaded_video.size > 50 * 1024 * 1024:
            st.error("This video exceeds the 50 MB upload limit. Choose a smaller file.")
        else:
            st.video(uploaded_video)

        if st.button(
            "🎬 Analyse Video",
            use_container_width=True
        ):

            if not backend_connected:

                st.error("FastAPI backend is not running.")

            elif not model_configured:

                st.error("YOLO model is not configured.")

            elif uploaded_video.size > 50 * 1024 * 1024:

                st.error("Video exceeds the 50 MB upload limit.")

            else:

                with st.spinner(
                    "Processing video. This may take some time..."
                ):

                    result = detect_video(uploaded_video)

                if result:

                    detections = result.get("detections", [])

                    counts = calculate_counts(detections)

                    st.session_state.video_result = {
                        "filename": result.get(
                            "filename",
                            uploaded_video.name
                        ),
                        "signature": video_signature,
                        "detections": detections,
                        "counts": counts,
                        "sampled_fps": result.get(
                            "sampled_frames_per_second",
                            2
                        )
                    }

                    if detections:
                        st.success(
                            f"Video analysis completed — {len(detections)} "
                            "damage instance(s) detected."
                        )
                    else:
                        st.info(
                            "Analysis completed. No road damage was detected "
                            "in the sampled frames. This does not guarantee "
                            "that the entire road is damage-free."
                        )

        # Display the most recent result.
        if (
            st.session_state.video_result
            and st.session_state.video_result.get("signature") == video_signature
        ):

            result = st.session_state.video_result

            detections = result["detections"]
            counts = result["counts"]

            st.divider()

            st.markdown("## Video Analysis Results")

            # Summary metrics.
            unique_timestamps = {
                detection.get("timestamp_seconds")
                for detection in detections
                if detection.get("timestamp_seconds") is not None
            }

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric(
                    "Total Damages",
                    len(detections)
                )

            with col2:
                st.metric(
                    "Frames With Detections",
                    len(unique_timestamps)
                )

            with col3:
                st.metric(
                    "Damage Categories",
                    sum(1 for count in counts.values() if count > 0)
                )

            with col4:
                st.metric(
                    "Sampling Rate",
                    f"{result['sampled_fps']} FPS"
                )

            st.divider()

            # Damage distribution.
            st.markdown("### Damage Distribution")

            damage_data = pd.DataFrame({
                "Damage Type": [
                    DAMAGE_CLASSES[code]
                    for code in DAMAGE_CLASSES
                ],
                "Count": [
                    counts[code]
                    for code in DAMAGE_CLASSES
                ]
            })

            if detections:

                fig = px.pie(
                    damage_data[damage_data["Count"] > 0],
                    names="Damage Type",
                    values="Count",
                    hole=0.55,
                    color="Damage Type",
                    color_discrete_map={
                        DAMAGE_CLASSES[code]: CLASS_COLORS[code]
                        for code in DAMAGE_CLASSES
                    }
                )

                fig.update_layout(
                    paper_bgcolor="#0B1120",
                    plot_bgcolor="#0B1120",
                    font_color="#CBD5E1"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.info("No road damage was detected in this video.")

            st.divider()

            # Detection timeline.
            st.markdown("### Detection Timeline")

            if detections:

                timeline_data = []

                for detection in detections:

                    code = detection.get("class", "Unknown")

                    timeline_data.append({
                        "Timestamp (seconds)": detection.get(
                            "timestamp_seconds",
                            0
                        ),
                        "Damage Code": code,
                        "Damage Type": get_damage_name(code),
                        "Confidence": detection.get(
                            "confidence",
                            0
                        )
                    })

                timeline_df = pd.DataFrame(timeline_data)

                timeline_df = timeline_df.sort_values(
                    by="Timestamp (seconds)"
                )

                st.dataframe(
                    timeline_df,
                    use_container_width=True,
                    hide_index=True
                )

                fig = px.scatter(
                    timeline_df,
                    x="Timestamp (seconds)",
                    y="Damage Type",
                    color="Damage Code",
                    size="Confidence",
                    hover_data=["Confidence"]
                )

                fig.update_layout(
                    paper_bgcolor="#0B1120",
                    plot_bgcolor="#111827",
                    font_color="#CBD5E1",
                    xaxis_title="Video Timestamp (seconds)",
                    yaxis_title="Detected Damage"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                # CSV download.
                csv_data = timeline_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="📥 Download Detection Report (CSV)",
                    data=csv_data,
                    file_name="roadwatch_video_report.csv",
                    mime="text/csv",
                    use_container_width=True
                )

            else:

                st.info(
                    "The model did not detect any road damage."
                )

            st.divider()

            # Individual detection cards.
            st.markdown("### Individual Detections")

            if detections:

                for index, detection in enumerate(detections, 1):

                    code = detection.get("class", "Unknown")

                    confidence = float(
                        detection.get("confidence", 0)
                    )

                    timestamp = detection.get(
                        "timestamp_seconds",
                        0
                    )

                    damage_name = get_damage_name(code)

                    with st.expander(
                        f"Detection {index} — {damage_name} "
                        f"at {timestamp:.2f}s"
                    ):

                        st.write(f"Damage Code: {code}")

                        st.write(
                            f"Confidence: {confidence:.2%}"
                        )

                        st.progress(
                            max(0.0, min(confidence, 1.0))
                        )

                        st.write(
                            f"Timestamp: {timestamp:.2f} seconds"
                        )

            else:
                st.info(
                    "🔍 **No detections to display**\\n\\n"
                    "No road damage was detected in the sampled video frames. "
                    "This does not guarantee that the entire road is damage-free."
                )


# ==========================================================
# REPORTS
# ==========================================================

elif page == "Reports":

    st.markdown("## 📊 Damage Reports")
    st.caption(
        "Review image-analysis statistics, damage distribution, and session history."
    )
    st.divider()

    (
        total_images,
        total_damages,
        total_potholes,
        class_totals
    ) = get_analysis_totals()

    total_categories = sum(1 for value in class_totals.values() if value > 0)
    avg_damages = total_damages / total_images if total_images else 0

    # Summary cards.
    st.markdown("### Session Overview")
    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

    summary_cards = [
        (metric_col1, "🖼️", "Images Analysed", total_images, "Images processed this session"),
        (metric_col2, "⚠️", "Total Damages", total_damages, "Detected damage instances"),
        (metric_col3, "🕳️", "Potholes Found", total_potholes, "D40 classifications"),
        (metric_col4, "📌", "Active Categories", total_categories, "Categories with detections"),
    ]

    for column, icon, label, value, helper in summary_cards:
        with column:
            st.markdown(
                f"""
                <div style="
                    background: linear-gradient(145deg, #172338, #111827);
                    border: 1px solid #263247;
                    border-radius: 16px;
                    padding: 20px 18px;
                    min-height: 145px;
                ">
                    <div style="font-size: 25px;">{icon}</div>
                    <div style="color:#94A3B8;font-size:14px;margin-top:10px;">{label}</div>
                    <div style="font-size:32px;font-weight:800;color:#F1F5F9;margin-top:5px;">{value}</div>
                    <div style="color:#64748B;font-size:12px;margin-top:5px;">{helper}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.divider()

    # Distribution chart and category summary.
    left_col, right_col = st.columns([1.15, 1])

    with left_col:
        st.markdown("### Damage Distribution")
        chart_data = pd.DataFrame({
            "Damage Code": list(DAMAGE_CLASSES.keys()),
            "Damage Type": list(DAMAGE_CLASSES.values()),
            "Detections": [class_totals[code] for code in DAMAGE_CLASSES]
        })

        if total_damages > 0:
            fig = px.pie(
                chart_data[chart_data["Detections"] > 0],
                names="Damage Type",
                values="Detections",
                hole=0.62,
                color="Damage Code",
                color_discrete_map=CLASS_COLORS
            )
            fig.update_traces(
                textposition="inside",
                textinfo="percent+label",
                hole=0.62
            )
            fig.update_layout(
                paper_bgcolor="#0B1120",
                plot_bgcolor="#0B1120",
                font_color="#CBD5E1",
                showlegend=True,
                legend_title_text="Damage Type",
                margin=dict(t=20, b=20, l=10, r=10)
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(
                "No image-analysis data is available yet. Analyse an image "
                "to populate the damage distribution."
            )

    with right_col:
        st.markdown("### Category Breakdown")
        for code, name in DAMAGE_CLASSES.items():
            count = class_totals[code]
            percentage = (count / total_damages * 100) if total_damages else 0
            color = CLASS_COLORS[code]

            st.markdown(
                f"""
                <div style="
                    background:#111827;
                    border:1px solid #263247;
                    border-left:5px solid {color};
                    border-radius:12px;
                    padding:13px 16px;
                    margin-bottom:12px;
                ">
                    <div style="display:flex;justify-content:space-between;gap:12px;">
                        <div>
                            <span style="color:{color};font-weight:800;">{code}</span>
                            <span style="color:#CBD5E1;margin-left:10px;">{name}</span>
                        </div>
                        <div style="color:#F1F5F9;font-weight:800;">{count}</div>
                    </div>
                    <div style="height:7px;background:#263247;border-radius:10px;margin-top:12px;overflow:hidden;">
                        <div style="height:7px;width:{percentage:.2f}%;background:{color};border-radius:10px;"></div>
                    </div>
                    <div style="color:#64748B;font-size:12px;margin-top:6px;">{percentage:.1f}% of all detections</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.divider()

    # Session history table.
    st.markdown("### Image Analysis History")
    history = st.session_state.analysis_history

    if history:
        history_rows = []
        for index, item in enumerate(history, 1):
            row = {
                "No.": index,
                "Filename": item.get("filename", f"Image {index}"),
                "Analysed At": item.get("analysed_at", "Earlier session"),
                "Total Damages": item.get("total", 0)
            }
            for code, name in DAMAGE_CLASSES.items():
                row[name] = item.get("counts", {}).get(code, 0)
            history_rows.append(row)

        history_df = pd.DataFrame(history_rows)
        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv_bytes = history_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Export Image Analysis History (CSV)",
            data=csv_bytes,
            file_name="roadwatch_image_analysis_history.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.caption(
            f"Average detections per analysed image: {avg_damages:.2f}"
        )
    else:
        st.info(
            "📂 **No reports yet**\n\n"
            "Your image-analysis history will appear here after you analyse "
            "your first road image. Video analyses are shown on the Video "
            "Detection page and are not included in these image-session totals."
        )

    st.divider()
    st.caption(
        "Report data is based on analyses performed during the current "
        "Streamlit session. It is not permanent historical storage."
    )

# ==========================================================
# ABOUT & MODEL
# ==========================================================

elif page == "About & Model":

    st.markdown("## 🧠 About RoadWatch")
    st.markdown(
        '<div class="section-subtitle">'
        'Project overview, detection classes and reported model evaluation.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="hero-panel" style="padding:2rem 2.4rem;">
            <div class="hero-eyebrow">Computer vision for road monitoring</div>
            <div style="color:#F8FAFC;font-size:2rem;font-weight:800;letter-spacing:-1px;">
                Turning road imagery into actionable detections.
            </div>
            <div class="hero-copy" style="margin-top:0.8rem;">
                RoadWatch is an AI-powered road-damage detection project.
                It uses a YOLOv8 object-detection model to locate and classify
                four road-damage categories in uploaded images and sampled video frames.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")
    st.markdown("### Model Configuration")

    model_col1, model_col2, model_col3 = st.columns(3)
    with model_col1:
        metric_card("🧠", "MODEL", "YOLOv8s", "Final project model")
    with model_col2:
        metric_card("📐", "INPUT SIZE", "640 × 640", "Configured inference image size")
    with model_col3:
        metric_card("🧪", "TRAINING", "100 epochs", "Reported final model training run")

    st.markdown("### Reported Test Performance")

    performance_col1, performance_col2, performance_col3 = st.columns(3)
    with performance_col1:
        st.metric("mAP50", "38.07%")
    with performance_col2:
        st.metric("Precision", "56.41%")
    with performance_col3:
        st.metric("Recall", "36.55%")

    st.caption(
        "These are the project's reported test metrics. They describe evaluation "
        "on the test dataset and should not be interpreted as a guarantee for every "
        "new image or video."
    )

    st.divider()
    st.markdown("### Damage Class Reference")

    for code, name in DAMAGE_CLASSES.items():
        color = CLASS_COLORS[code]
        st.markdown(
            f"""
            <div style="
                display:flex;
                align-items:center;
                gap:16px;
                background:#111827;
                border:1px solid #263247;
                border-left:5px solid {color};
                border-radius:12px;
                padding:15px 18px;
                margin-bottom:10px;
            ">
                <div style="min-width:52px;color:{color};font-weight:800;">{code}</div>
                <div style="color:#F1F5F9;font-weight:650;">{name}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()
    st.markdown("### Application Workflow")

    st.write(
        "1. A user uploads an image or supported video through the Streamlit interface.\n"
        "2. The frontend sends the media to the FastAPI backend.\n"
        "3. The backend runs inference using the configured YOLOv8 model.\n"
        "4. The frontend presents returned detections, confidence values, "
        "timestamps (for video), and downloadable reports."
    )

    st.info(
        "RoadWatch is a decision-support and demonstration system. "
        "A result with no detections does not prove that a road is free of damage. "
        "Always interpret model output in context."
    )

    st.caption("RoadWatch v1.0 · AI-Powered Road Intelligence")

