const validation = new JustValidate('#fraud-form');

const fields = ['Time', 'Amount',
    ...Array.from({ length: 28 }, (_, i) => 'V' + (i + 1))
];

fields.forEach(f => {
    validation.addField(`#${f}`, [
        { rule: 'required' },
        { rule: 'number' }
    ]);
});

// Toast Helper
const toastElement = document.getElementById('liveToast');
const toastBody = document.getElementById('toast-message');
const toast = new bootstrap.Toast(toastElement);

function showErrorToast(message) {
    toastBody.textContent = message;
    toast.show();
}

validation.onSuccess(async function () {
    const data = {};
    fields.forEach(f => {
        data[f] = parseFloat(document.getElementById(f).value);
    });

    try {
        const response = await fetch('api/v1/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data)
        });

        if (!response.ok) {
            const errorData = await response.json();
            const error = new Error(errorData.detail || 'Prediction failed.');
            error.status = response.status;
            throw error;
        }

        const result = await response.json();

        const resultBox = document.getElementById('result');
        resultBox.classList.remove('d-none', 'alert-danger', 'alert-success');

        if (result.is_fraud) {
            resultBox.classList.add('alert-danger');
            resultBox.innerHTML = `
                <b>Fraud Detected!</b><br>
                Probability: ${(result.probability * 100).toFixed(2)}%
            `;
        } else {
            resultBox.classList.add('alert-success');
            resultBox.innerHTML = `
                <b>Legitimate Transaction</b><br>
                Probability: ${(result.probability * 100).toFixed(2)}%
            `;
        }
    } catch (error) {
        console.error(error);
        showErrorToast(error.message || "An unexpected error occurred during prediction.", error.status || 500);
    }
});

// Test Data
const legitData = {
    "Time": 406, "Amount": 149.62,
    "V1": -1.359807, "V2": -0.072781, "V3": 2.536347, "V4": 1.378155, "V5": -0.338321, "V6": 0.462388,
    "V7": 0.239599, "V8": 0.098698, "V9": 0.363787, "V10": 0.090794, "V11": -0.551600, "V12": -0.617801,
    "V13": -0.991390, "V14": -0.311169, "V15": 1.468177, "V16": -0.470401, "V17": 0.207971, "V18": 0.025791,
    "V19": 0.403993, "V20": 0.251412, "V21": -0.018307, "V22": 0.277838, "V23": -0.110474, "V24": 0.066928,
    "V25": 0.128539, "V26": -0.189115, "V27": 0.133558, "V28": -0.021053
};

const fraudData = {
    "Time": 472, "Amount": 0.0,
    "V1": -2.312227, "V2": 1.951992, "V3": -1.609851, "V4": 3.997906, "V5": -0.522188, "V6": -1.426545,
    "V7": -2.537387, "V8": 1.391657, "V9": -2.770089, "V10": -2.772272, "V11": 3.202033, "V12": -2.899907,
    "V13": -0.595222, "V14": -4.289254, "V15": 0.389724, "V16": -1.140747, "V17": -2.830056, "V18": -0.016822,
    "V19": 0.416956, "V20": 0.126911, "V21": 0.517232, "V22": -0.035049, "V23": -0.465211, "V24": 0.320198,
    "V25": 0.044519, "V26": 0.177840, "V27": 0.261145, "V28": -0.143276
};

function populateForm(data) {
    Object.keys(data).forEach(key => {
        const field = document.getElementById(key);
        if (field) {
            field.value = data[key];
        }
    });
}

document.getElementById('test-legit').addEventListener('click', () => populateForm(legitData));
document.getElementById('test-fraud').addEventListener('click', () => populateForm(fraudData));

// Batch Prediction Handling
const batchForm = document.getElementById('batch-form');
const batchFile = document.getElementById('batchFile');
const batchResult = document.getElementById('batch-result');
const downloadSection = document.getElementById('download-section');
const downloadLink = document.getElementById('download-link');

batchForm.addEventListener('submit', async (e) => {
    e.preventDefault();

    if (!batchFile.files[0]) {
        showBatchError('Please select a file.');
        return;
    }

    const formData = new FormData();
    formData.append('file', batchFile.files[0]);

    try {
        const response = await fetch('api/v1/batch-predict', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            const errorData = await response.json();
            const error = new Error(errorData.detail || 'Batch prediction failed.');
            error.status = response.status;
            throw error;
        }

        const blob = await response.blob();
        const url = window.URL.createObjectURL(blob);

        // Show success and setup download
        batchResult.classList.remove('d-none', 'alert-danger');
        batchResult.classList.add('alert-success');
        batchResult.innerHTML = '<b>Prediction Successful!</b> Download the results below.';

        downloadLink.href = url;
        downloadLink.download = 'predictions.csv';
        downloadSection.classList.remove('d-none');

    } catch (error) {
        showBatchError(error.message);
    }
});

function showBatchError(msg) {
    showErrorToast(msg);
}

// Reset Batch Modal on Close
const batchModal = document.getElementById('batchPredictionModal');
if (batchModal) {
    batchModal.addEventListener('hidden.bs.modal', () => {
        batchForm.reset();
        batchResult.classList.add('d-none');
        batchResult.classList.remove('alert-success', 'alert-danger');
        downloadSection.classList.add('d-none');
        downloadLink.href = '#';
    });
}
