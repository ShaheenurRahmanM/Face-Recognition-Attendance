import streamlit as st
import cv2
import time
import numpy as np
from deepface import DeepFace

st.set_page_config(page_title="Face Recognition Attendance", layout="centered")
st.title("Face Recognition Attendance System")

# Store registered users (name → embedding)
if "registered_users" not in st.session_state:
    st.session_state.registered_users = {}

if "name_locked" not in st.session_state:
    st.session_state.name_locked = False


# ---------- Helper: Extract Embedding ----------
def get_embedding(frame):
    try:
        embedding = DeepFace.represent(
            img_path=frame, model_name="Facenet", enforce_detection=True
        )[0]["embedding"]
        return embedding
    except Exception:
        return None


# ---------- Cosine Similarity ----------
def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))


# ---------- Register Face ----------
st.subheader("Register Face")

if not st.session_state.name_locked:
    name = st.text_input("Enter your name to register")
else:
    name = st.text_input("Registered Name", value=list(st.session_state.registered_users.keys())[0], disabled=True)

if st.button("Register") and not st.session_state.name_locked:
    if not name:
        st.error("Please enter your name first.")
    else:
        st.info("Camera starting... Look into the camera for 5 seconds.")

        cap = cv2.VideoCapture(0)
        placeholder = st.empty()
        start_time = time.time()
        embedding = None

        while True:
            ret, frame = cap.read()
            if not ret:
                st.error("Camera not working")
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            placeholder.image(frame_rgb, channels="RGB")

            if time.time() - start_time > 5:
                embedding = get_embedding(frame)
                break

        cap.release()
        placeholder.empty()  

        if embedding is not None:
            st.session_state.registered_users[name] = embedding
            st.session_state.name_locked = True  
            st.success(f"✅ Face Registered for {name}")
        else:
            st.error("❌ No face detected. Try again.")


# ---------- Mark Attendance ----------
st.subheader("Mark Attendance")
if st.button("Mark Attendance"):
    if not st.session_state.registered_users:
        st.error("Please register at least one user first.")
    else:
        st.info("Camera starting... Look into the camera.")
        cap = cv2.VideoCapture(0)
        placeholder = st.empty()
        matched_name = None
        start_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                st.error("Camera not working")
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            placeholder.image(frame_rgb, channels="RGB")

            embedding = get_embedding(frame)
            if embedding is not None:
                for name, reg_embedding in st.session_state.registered_users.items():
                    sim = cosine_similarity(reg_embedding, embedding)
                    if sim > 0.7:
                        matched_name = name
                        break
                if matched_name:
                    break

            # Timeout after 5 seconds
            if time.time() - start_time > 5:
                break

        cap.release()
        placeholder.empty()

        if matched_name:
            st.success(f"✅ Attendance Marked for {matched_name}")
        else:
            st.error("❌ Face didn't match")





# Older version (Without Name Locking)

# import streamlit as st
# import cv2
# import time
# import numpy as np
# from deepface import DeepFace

# st.set_page_config(page_title="Face Recognition Attendance", layout="centered")
# st.title("Face Recognition Attendance System")

# # Store registered users (name → embedding)
# if "registered_users" not in st.session_state:
#     st.session_state.registered_users = {}


# # ---------- Helper: Extract Embedding ----------
# def get_embedding(frame):
#     try:
#         embedding = DeepFace.represent(
#             img_path=frame, model_name="Facenet", enforce_detection=True
#         )[0]["embedding"]
#         return embedding
#     except Exception:
#         return None


# # ---------- Cosine Similarity ----------
# def cosine_similarity(vec1, vec2):
#     return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))


# # ---------- Register Face ----------
# st.subheader("Register Face")
# name = st.text_input("Enter your name to register")

# if st.button("Register"):
#     if not name:
#         st.error("Please enter your name first.")
#     else:
#         st.info("Camera starting... Look into the camera for 5 seconds.")

#         cap = cv2.VideoCapture(0)
#         placeholder = st.empty()
#         start_time = time.time()
#         embedding = None

#         while True:
#             ret, frame = cap.read()
#             if not ret:
#                 st.error("Camera not working")
#                 break

#             frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#             placeholder.image(frame_rgb, channels="RGB")

#             if time.time() - start_time > 5:
#                 embedding = get_embedding(frame)
#                 break

#         cap.release()
#         placeholder.empty()  # Close preview

#         if embedding is not None:
#             st.session_state.registered_users[name] = embedding
#             st.success(f"✅ Face Registered for {name}")
#         else:
#             st.error("❌ No face detected. Try again.")


# # ---------- Mark Attendance ----------
# st.subheader("Mark Attendance")
# if st.button("Mark Attendance"):
#     if not st.session_state.registered_users:
#         st.error("⚠️ Please register at least one user first.")
#     else:
#         st.info("Camera starting... Look into the camera.")
#         cap = cv2.VideoCapture(0)
#         placeholder = st.empty()
#         matched_name = None
#         start_time = time.time()

#         while True:
#             ret, frame = cap.read()
#             if not ret:
#                 st.error("Camera not working")
#                 break

#             frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#             placeholder.image(frame_rgb, channels="RGB")

#             embedding = get_embedding(frame)
#             if embedding is not None:
#                 for name, reg_embedding in st.session_state.registered_users.items():
#                     sim = cosine_similarity(reg_embedding, embedding)
#                     if sim > 0.7:  # similarity threshold
#                         matched_name = name
#                         break
#                 if matched_name:
#                     break

#             # Timeout after 5 seconds
#             if time.time() - start_time > 5:
#                 break

#         cap.release()
#         placeholder.empty()  # Close preview

#         if matched_name:
#             st.success(f"✅ Attendance Marked for {matched_name}")
#         else:
#             st.error("❌ Face didn't match")


