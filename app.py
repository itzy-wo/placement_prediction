# Import Streamlit and the project's prediction functions.
import streamlit as st

from src.predict_pipeline import load_artifacts, predict_student


# Set the page title and use Streamlit's theme for colors.
st.set_page_config(page_title="Campus Placement Predictor", page_icon="🎓")
st.title("🎓 Campus Placement Predictor")
st.write("Enter your details to check your placement chances.")


# Load the saved scaler and model once, and show a useful error if loading fails.
@st.cache_resource
def get_artifacts():
    return load_artifacts()


try:
    scaler, model = get_artifacts()
except Exception:
    st.error(
        "Could not load the saved model. Check that the scaler and model files "
        "are available in the artifacts folder."
    )
    st.stop()


# Collect the 10 student inputs in two columns.
with st.form("student_form"):
    left_column, right_column = st.columns(2)

    with left_column:
        cgpa = st.number_input(
            "CGPA", min_value=0.0, max_value=10.0, value=7.0, step=0.1
        )
        internships = st.number_input(
            "Internships", min_value=0, max_value=10, value=0, step=1
        )
        projects = st.number_input(
            "Projects", min_value=0, max_value=10, value=0, step=1
        )
        workshops = st.number_input(
            "Workshops/Certifications", min_value=0, max_value=10, value=0, step=1
        )
        aptitude_score = st.number_input(
            "Aptitude Test Score", min_value=0, max_value=100, value=50, step=1
        )

    with right_column:
        soft_skills_rating = st.number_input(
            "Soft Skills Rating", min_value=0.0, max_value=5.0, value=3.0, step=0.1
        )
        extracurricular_activities = st.selectbox(
            "Extracurricular Activities", ["No", "Yes"]
        )
        placement_training = st.selectbox("Placement Training", ["No", "Yes"])
        ssc_marks = st.number_input(
            "SSC Marks", min_value=0, max_value=100, value=75, step=1
        )
        hsc_marks = st.number_input(
            "HSC Marks", min_value=0, max_value=100, value=75, step=1
        )

    submitted = st.form_submit_button("Check my placement chances")


# Create the exact feature dictionary and show the prediction after submission.
if submitted:
    student = {
        "CGPA": cgpa,
        "Internships": internships,
        "Projects": projects,
        "Workshops_Certifications": workshops,
        "AptitudeTestScore": aptitude_score,
        "SoftSkillsRating": soft_skills_rating,
        "ExtracurricularActivities": int(extracurricular_activities == "Yes"),
        "PlacementTraining": int(placement_training == "Yes"),
        "SSC_Marks": ssc_marks,
        "HSC_Marks": hsc_marks,
    }

    label, probability = predict_student(student, scaler=scaler, model=model)

    if label == "Placed":
        st.balloons()
        st.success(
            f"🎉 Congratulations! You are placed (chance: {probability:.0%})."
        )
    else:
        st.error(
            f"😔 Unfortunately, you won't be placed this time "
            f"(chance: {probability:.0%})."
        )

        # Add a practical tip for each input that is below its target.
        tips = []
        if cgpa < 7:
            tips.append("Improve your CGPA to 7 or higher.")
        if internships < 1:
            tips.append("Try to complete at least one internship.")
        if projects < 2:
            tips.append("Build at least two projects.")
        if aptitude_score < 70:
            tips.append("Work toward an aptitude test score of 70 or higher.")
        if soft_skills_rating < 4:
            tips.append("Practice your soft skills and aim for a rating of 4 or higher.")
        if workshops < 1:
            tips.append("Attend at least one workshop or certification.")
        if placement_training == "No":
            tips.append("Take part in placement training.")
        if extracurricular_activities == "No":
            tips.append("Participate in an extracurricular activity.")

        if tips:
            st.write("🎯 Try to improve these areas:")
            st.markdown("\n".join(f"- {tip}" for tip in tips))
        else:
            st.info("💪 Strong profile. Keep going!")


# Keep the model's limitations visible at the bottom of the page.
st.caption("Based on past campus data. A guide, not a guarantee. Cutoff: 50%.")