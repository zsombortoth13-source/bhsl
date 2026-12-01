# Broker replay

The monthly-high breakout strategy traded day by day on a simulated Interactive Brokers futures account, shown like a TradingView bar replay: fixed settings or a walk-forward, each market's share of the account, two setup presets, result statistics (drawdown with known crises, yearly returns, walk-forward figures) and a music player.

Run locally:

    pip install -r requirements.txt
    streamlit run broker_sim_ui.py

## Put it on Streamlit Community Cloud

1. On GitHub, create a **new repository** (choose private if others should not see the strategy code).
2. In it, choose **Add file > Upload files**, open this folder, select everything (Ctrl+A), drop it on the page and press **Commit changes**.
3. On share.streamlit.io, create an app from that repository. **Main file path:** `broker_sim_ui.py`. In the advanced settings pick **Python 3.12** or newer.

Optional: also drag the `data_tradingview` folder (from the project folder) onto GitHub's upload page. Without it the app downloads the price files from TradingView during the first run (1-2 minutes for the nine baseline markets, longer for the stocks; if the download fails, the run stops with an error). The `.streamlit` folder gives the same colours and font as on your computer.

## Online, differently from your computer

- The music link is kept for your visit only and is not saved: a saved file would be shared by every visitor.
- A walk-forward uses 2 helper processes and is slower on the small server.
- Built for one person at a time: while one visitor's walk-forward runs, others cannot start a run.

## To update

On your computer run `.venv\Scripts\python.exe make_upload_folder.py`, then upload the files of `upload_broker_replay` again (replace the ones that exist).
