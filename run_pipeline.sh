#!/usr/bin/env bash
# Run the whole project pipeline in the correct order.
# Usage: ./run_pipeline.sh
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
    echo "Creating virtual environment ..."
    python3 -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

echo "Installing dependencies ..."
pip install -q --upgrade pip
pip install -q -r requirements.txt

echo "1/4 Downloading the SpamAssassin corpus ..."
python download_data.py

echo "2/4 Building data/emails.csv ..."
python prepare_data.py

echo "3/4 Running exploratory data analysis ..."
python explore_data.py

echo "4/4 Training and evaluating all models ..."
python train_models.py

echo
echo "Pipeline finished."
echo "Launch the web app with: streamlit run app.py"
