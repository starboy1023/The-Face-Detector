
// ==================================
// THE FACE DETECTOR
// Frontend JavaScript
// ==================================

// Get HTML elements
const imageInput = document.getElementById("imageInput");
const uploadArea = document.getElementById("uploadArea");
const previewSection = document.getElementById("previewSection");
const previewImage = document.getElementById("previewImage");
const detectBtn = document.getElementById("detectBtn");

const loading = document.getElementById("loading");
const resultSection = document.getElementById("resultSection");
const resultMessage = document.getElementById("resultMessage");
const confidenceList = document.getElementById("confidenceList");

const resultImage = document.getElementById("resultImage");
const downloadBtn = document.getElementById("downloadBtn");
const errorMessage = document.getElementById("errorMessage");

let selectedFile = null;


// ==================================
// FILE VALIDATION
// ==================================

function validateFile(file) {

    const allowedTypes = [
        "image/jpeg",
        "image/png",
        "image/heic",
        "image/heif"
    ];

    const allowedExtensions = [
        "jpg",
        "jpeg",
        "png",
        "heic",
        "heif"
    ];

    const extension = file.name.split(".").pop().toLowerCase();

    if (!allowedTypes.includes(file.type) && !allowedExtensions.includes(extension)) {
        showError("Please select a JPG, JPEG, PNG, HEIC or HEIF image.");
        return false;
    }

    if (file.size > 4 * 1024 * 1024) {
        showError("Image size must not exceed 4 MB.");
        return false;
    }

    return true;
}



// ==================================
// DISPLAY ERROR
// ==================================

function showError(message) {

    errorMessage.textContent = message;
    errorMessage.classList.remove("hidden");
}


// ==================================
// HANDLE IMAGE SELECTION
// ==================================

function handleImage(file) {

    if (!file) return;

    errorMessage.classList.add("hidden");

    if (!validateFile(file)) {
        return;
    }

    selectedFile = file;

    const reader = new FileReader();

    reader.onload = function(event) {

        previewImage.src = event.target.result;

        previewSection.classList.remove("hidden");
        resultSection.classList.add("hidden");

        uploadArea.classList.add("hidden");
    };

    reader.readAsDataURL(file);
}


// ==================================
// FILE INPUT
// ==================================

imageInput.addEventListener("change", function(event) {

    const file = event.target.files[0];

    handleImage(file);

});


// ==================================
// DRAG AND DROP
// ==================================

uploadArea.addEventListener("dragover", function(event) {

    event.preventDefault();

    uploadArea.classList.add("dragover");

});


uploadArea.addEventListener("dragleave", function() {

    uploadArea.classList.remove("dragover");

});


uploadArea.addEventListener("drop", function(event) {

    event.preventDefault();

    uploadArea.classList.remove("dragover");

    const file = event.dataTransfer.files[0];

    handleImage(file);

});


// ==================================
// SEND IMAGE TO FLASK
// ==================================

detectBtn.addEventListener("click", async function() {

    if (!selectedFile) {
        showError("Please select an image first.");
        return;
    }

    errorMessage.classList.add("hidden");
    resultSection.classList.add("hidden");

    previewSection.classList.add("hidden");
    loading.classList.remove("hidden");

    detectBtn.disabled = true;

    const formData = new FormData();

    formData.append("image", selectedFile);

    try {

        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Detection failed.");
        }

        displayResults(data);

    } catch (error) {

        showError(error.message);

        previewSection.classList.remove("hidden");

    } finally {

        loading.classList.add("hidden");
        detectBtn.disabled = false;

    }

});


// ==================================
// DISPLAY DETECTION RESULTS
// ==================================

function displayResults(data) {

    resultSection.classList.remove("hidden");

    confidenceList.innerHTML = "";

    if (data.detected) {

        resultMessage.textContent =
            `Herbert detected! ${data.count} detection(s) found.`;

        resultMessage.className = "result-message success";

        data.detections.forEach(function(detection) {

            const item = document.createElement("div");

            item.className = "confidence-item";

            const name = document.createElement("span");
            name.textContent = detection.class;

            const confidence = document.createElement("strong");
            confidence.textContent = detection.confidence + "%";

            item.appendChild(name);
            item.appendChild(confidence);

            confidenceList.appendChild(item);

        });

    } else {

        resultMessage.textContent =
            "Herbert was not detected in this image.";

        resultMessage.className = "result-message failure";

    }

   // Display annotated image
resultImage.src = data.image;
console.log("Image URL prefix:", data.image.substring(0, 50));
console.log("Image URL length:", data.image.length);

// Set download link
downloadBtn.href = data.image;
downloadBtn.download = "herbert-detection-result.jpg";
}


// ==================================
// RESET FOR A NEW IMAGE
// ==================================

function resetDetector() {

    selectedFile = null;

    imageInput.value = "";

    previewImage.src = "";
    resultImage.src = "";

    previewSection.classList.add("hidden");
    resultSection.classList.add("hidden");

    uploadArea.classList.remove("hidden");

    errorMessage.classList.add("hidden");

}
