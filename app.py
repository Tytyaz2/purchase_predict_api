import pandas as pd
import json
from flask import Flask, request, jsonify

from src.model import Model

app = Flask(__name__)
model = Model()


@app.route("/", methods=["GET"])
def home():
    # At beginning, we load model from MLflow
    return ("OK !", 200)


@app.route("/predict", methods=["POST"])
def predict():
    print("\n--- NOUVELLE REQUÊTE REÇUE ---")

    # 1. Vérification de ce qu'on reçoit
    body = request.get_json()
    print(f"[PRINT 1] Type de 'body' : {type(body)}")
    print(f"[PRINT 2] Contenu de 'body' : {body}")

    # 2. Vérification de la création du DataFrame
    try:
        # TEST : On essaie ta méthode initiale
        df = pd.read_json(body)

        # ASTUCE : Si ça plante juste au-dessus, essaie plutôt la ligne ci-dessous :
        # df = pd.DataFrame(body)

        print(f"[PRINT 3] Type du DataFrame : {type(df)}")
        print(f"[PRINT 4] Dimensions (shape) : {df.shape}")
        print(f"[PRINT 5] Aperçu des données :\n{df.head()}")
    except Exception as e:
        print(f"[ERREUR PANDAS] Impossible de créer le DataFrame : {e}")
        return jsonify({"error": "Erreur de formatage Pandas"}), 500

    # 3. Vérification de ce que le modèle attend et renvoie
    try:
        pred_raw = model.predict(df)
        print(f"[PRINT 6] Type de retour du modèle : {type(pred_raw)}")
        print(f"[PRINT 7] Contenu brut du retour : {pred_raw}")

        # Si pred_raw est un tuple, on ne peut pas faire .flatten() dessus directement !
        results = [int(x) for x in pred_raw.flatten()]
        print(f"[PRINT 8] Résultats finaux formatés : {results}")

        return jsonify(results), 200

    except Exception as e:
        print(f"[ERREUR MODÈLE] Problème lors de la prédiction ou du flatten : {e}")
        return jsonify({"error": "Erreur lors de la prédiction"}), 500


if __name__ == "__main__":
    app.run(port=5000, debug=True)
