# Shopper Spectrum

### Customer Segmentation and Product Recommendations in E-Commerce

🚀 **Live Demo:** [Launch Shopper Spectrum](https://shopper-spectrum07.streamlit.app/)

Shopper Spectrum is a machine learning-based application that analyzes e-commerce transaction data to identify customer purchasing patterns, segment customers based on their behavior, and recommend similar products.

The project combines **RFM Analysis, K-Means Clustering, and Collaborative Filtering** to transform raw retail transactions into actionable business insights.

## Project Objectives

- Analyze customer purchasing behavior using transaction data.
- Segment customers based on Recency, Frequency, and Monetary value.
- Identify meaningful customer groups using K-Means clustering.
- Predict the customer segment for new RFM inputs.
- Recommend similar products using a nearest-neighbors recommendation model.
- Present insights through an interactive Streamlit dashboard.

## Application Features

### 1. Overview

- Key business metrics and customer statistics.
- Customer and transaction insights.
- Summary of customer segments.

### 2. Exploratory Data Analysis

- Transaction and sales analysis.
- Product and country-level insights.
- Visual exploration of purchasing patterns.

### 3. Customer Clustering

- RFM-based customer segmentation.
- K-Means clustering with four customer segments.
- Cluster distribution and customer profiles.

### 4. Predict Customer Segment

- Enter Recency, Frequency, and Monetary values.
- Predict the corresponding customer segment using the trained model.

### 5. Product Recommendations

- Select a product.
- Discover similar products using a nearest-neighbors model.
- Explore product similarity through visualizations.

## Customer Segments

| Segment | Description |
|---|---|
| High-Value | Customers with high purchase frequency and monetary value. |
| At-Risk | Customers who have not purchased recently and show low engagement. |
| Occasional | Customers with relatively low purchase frequency. |
| Regular | Customers who purchase repeatedly and contribute consistent revenue. |

## Machine Learning Workflow

1. Load and inspect the Online Retail transaction dataset.
2. Remove duplicates, missing values, cancelled invoices, and invalid transactions.
3. Perform data cleaning and preprocessing.
4. Calculate Recency, Frequency, and Monetary values.
5. Apply log transformation to reduce skewness.
6. Standardize RFM features using StandardScaler.
7. Train a K-Means clustering model with four clusters.
8. Build a product-customer interaction matrix.
9. Train a nearest-neighbors recommendation model.
10. Save trained models and integrate them into the Streamlit application.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly
- Matplotlib
- Seaborn
- Joblib
- Jupyter Notebook

## Project Structure

```text
Shopper-Spectrum/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .gitattributes
│
├── data/
│   └── online_retail.csv
│
├── models/
│   ├── kmeans_model.pkl
│   ├── scaler.pkl
│   ├── recommendation_model.pkl
│   └── product_customer_matrix.pkl
│
└── notebooks/
    ├── 01_Shopper_Spectrum.ipynb
    └── Recommendation System.ipynb
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Nidhipadhiyar/Shopper-Spectrum.git
cd Shopper-Spectrum
```

### 2. Install Git LFS

The recommendation model and product-customer matrix are stored using Git LFS.

```bash
git lfs install
git lfs pull
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Trained Models

| Model / Artifact | Purpose |
|---|---|
| `kmeans_model.pkl` | Customer segmentation |
| `scaler.pkl` | RFM feature standardization |
| `recommendation_model.pkl` | Similar-product recommendations |
| `product_customer_matrix.pkl` | Product-customer interaction data |

## Dataset

The project uses the **Online Retail transaction dataset**, containing customer purchases, product information, invoice details, quantities, prices, and country information.

The dataset is used for customer behavior analysis, RFM feature engineering, segmentation, and product recommendations.

## Future Improvements

- Integrate real-time customer transaction data.
- Explore advanced clustering algorithms.
- Improve recommendation quality using additional recommendation techniques.
- Add customer lifetime value analysis.
- Extend the application with more interactive business intelligence features.

## Author

**Nidhi Padhiyar**

GitHub: [Nidhipadhiyar](https://github.com/Nidhipadhiyar)

---

*Shopper Spectrum — Turning retail transactions into customer intelligence.*