
import streamlit as st
import cv2
import tempfile
import os

from utils.pose_detection import detect_pose
from utils.squat_analysis import get_knee_angle, update_squat_count

st.set_page_config(
    page_title="AI Squat Analysis",
    page_icon="🏋️",
    layout="wide"
)

st.title("🏋️ AI Squat Analysis")
st.subheader("AI-Powered Squat Movement Analysis")

st.write("Upload a side-view squat video to analyse your movement.")

uploaded_video = st.file_uploader(
    "Upload your squat video",
    type=["mp4", "mov", "avi"]
)

if uploaded_video is not None:

    st.success("Video uploaded successfully!")

    video_bytes = uploaded_video.getvalue()
    st.video(video_bytes)

    if st.button("Start Squat Analysis"):

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        ) as temp_video:
            temp_video.write(video_bytes)
            video_path = temp_video.name

        cap = cv2.VideoCapture(video_path)

        st.subheader("Analysis Results")

        video_display = st.empty()

        col1, col2, col3 = st.columns(3)

        count_display = col1.empty()
        angle_display = col2.empty()
        position_display = col3.empty()

        progress = st.progress(0)

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        squat_state = {
            "count": 0,
            "position": "Standing"
        }

        if total_frames <= 0:
            st.error("Unable to read this video.")
        else:
            frame_count = 0

            while cap.isOpened():

                ret, frame = cap.read()

                if not ret:
                    break

                annotated_frame, landmarks = detect_pose(frame)

                knee_angle = None

                if landmarks is not None:
                    knee_angle = get_knee_angle(landmarks)

                squat_count, position = update_squat_count(
                    knee_angle,
                    squat_state
                )

                if knee_angle is not None:
                    angle_display.metric(
                        "Knee Angle",
                        f"{knee_angle:.1f}°"
                    )
                else:
                    angle_display.metric("Knee Angle", "Not visible")

                count_display.metric(
                    "Squat Count",
                    squat_count
                )

                position_display.metric(
                    "Position",
                    position
                )

                frame_rgb = cv2.cvtColor(
                    annotated_frame,
                    cv2.COLOR_BGR2RGB
                )

                video_display.image(
                    frame_rgb,
                    channels="RGB"
                )

                frame_count += 1

                progress.progress(
                    min(frame_count / total_frames, 1.0)
                )

            cap.release()
            os.remove(video_path)

            st.success("Squat analysis completed!")

            st.write("### Final Results")
            st.write("Total Squats:", squat_state["count"])

else:
    st.info("Please upload a squat video to begin.")
