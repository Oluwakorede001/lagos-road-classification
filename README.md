# Road Network Classification in Lagos

## Overview
This project focuses on simplifying and visualizing road networks in **Lagos** by classifying OpenStreetMap (OSM) roads into five practical categories:  
**highway**, **major**, **minor**, **local**, and **other**.  

The classification is **data-driven** and aimed at improving **urban mobility analysis**, **map readability**, and **traffic modeling**.  

Rather than taking a simple accuracy-driven approach, this work adopts a **research-oriented perspective**, emphasizing the challenges of **class imbalance**, **representation learning**, and **interpretability** in geospatial datasets.

---

## Objectives

### 1. Simplify Road Hierarchies
Map OSM highway tags into broader, meaningful categories for intuitive visualization and analytics:

| Original Tags                        | Classified As |
| ------------------------------------ | ------------- |
| motorway, trunk                      | highway       |
| primary, secondary                   | major         |
| tertiary                             | minor         |
| residential, living_street, service  | local         |
| unclassified, busway                 | other         |

---

### 2. Support Urban Mobility Research
- **Map Visualization:** Enable intuitive exploration of road types and their spatial distribution.  
- **Descriptive Analytics:** Compute metrics like road length, frequency, and directionality.  
- **Traffic Flow Insights:** Study road dominance and potential congestion patterns.  

---

### 3. Address Class Imbalance in Geospatial Data
- Apply oversampling techniques such as **SMOTE** to ensure underrepresented road categories are effectively learned by classification models.

---

## Research Motivation
Urban road network data often suffers from **skewed class distributions** — with certain road types (e.g., local roads) dominating, while others (e.g., highways) remain sparse.  

This imbalance can bias predictive models, leading to **poor generalization** in:
- Traffic forecasting
- Routing algorithms
- Urban planning applications  

By **addressing imbalance** and validating results beyond accuracy (e.g., **precision**, **recall**, **F1-score per class**), this project moves towards **robust, fair, and interpretable** road classification.

---

## Methodology

### **Data Source**
- Extracted Lagos road network data from **OpenStreetMap** via **osmnx**.

### **Feature Engineering**
- Encoded categorical features (e.g., highway type).
- Computed geometric features like road length and curvature.

### **Baseline Classification**
- Applied machine learning models to classify road segments into categories.

### **Imbalance Handling**
- Applied **SMOTE** for oversampling.
- Compared performance before and after balancing.

### **Evaluation Metrics**
- Overall accuracy  
- Class-wise precision, recall, and F1-score  
- Confusion matrix analysis to assess misclassification patterns  

---

## Results
- Improved **recall** and **F1-score** for minority classes (e.g., highways, minor roads) after applying SMOTE.  
- More balanced predictions across all road categories.  
- Classification maps visually confirmed improved detection of less common road types.

---

## Applications
- **Urban Planning:** Understand road type distribution for better infrastructure decisions.  
- **Traffic Modeling:** Support routing algorithms that respect road hierarchies.  
- **Data-Driven Policy:** Guide investments in underdeveloped or congested areas.  

---

## Installation
```bash
git clone https://github.com/<your-username>/lagos-road-classification.git
cd lagos-road-classification
pip install -r requirements.txt

Here’s the full Markdown section you can copy and paste directly into your README file — all properly formatted and ready for GitHub:

````markdown

---

## Dependencies

Make sure you have the following Python packages installed:

* osmnx
* geopandas
* pandas
* numpy
* scikit-learn
* imblearn

Install them with:

```bash
pip install osmnx geopandas pandas numpy scikit-learn imbalanced-learn
```

---

## 📝 Citation

If you use this work in your research, please cite:

```bibtex
@misc{lagosroadclassification2025,
  author = {Oluwakorede Oyewole},
  title = {Road Network Classification in Lagos: Addressing Class Imbalance in Geospatial Data},
  year = {2025},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/Oluwakorede001/lagos-road-classification.git}}
}
```

---

## 📄 License

This project is licensed under the MIT License.





