# AN2DL-I-Fantastici-4-Part-2  

# GitHub token generation  
	1.	Go to GitHub Settings → Developer settings → Personal access tokens → Tokens (classic)  
	2.	Click Generate new token → Generate new token (classic)  
	3.	Set a name and choose an expiration (recommended: 90 days)  
	4.	Under Scopes, enable at least: repo (full access to private repositories)  
	5.	Click Generate token and copy it immediately (you will NOT see it again)  
	6.	Save the token inside the an2dl.env file and in Kaggle Secrets  

# Colab — first setup
	1.	In VS Code, open Extensions  
	2.	Search for “Colab”  
	3.	Install the official Google extension  
	4.	In the notebook, click the kernel name (top-right) → Select Another Kernel  
	5.	Choose “Connect to Google Colab…”  
	6.	Follow Google login instructions  
	7.	Return to VS Code and select a Colab runtime (CPU/GPU/TPU)  
	8.	On Google Drive, create a folder named secrets  
	9.	Inside it, create the file an2dl.env as shown in the example in the repository  

# Colab — daily usage  
	1.	Open the most recent notebook in VS Code  
	2.	Click the kernel name (top-right) → select the Colab kernel  
  
# Kaggle — first setup  
	1.	Open any Kaggle notebook and select Add-ons in the top toolbar  
	2.	Add all secrets listed in the example an2dl.env file in the repository  
  
# Kaggle — daily usage  
	1.	Go to Kaggle and import the latest notebook  
	2.	Choose the runtime (CPU/GPU/TPU)  
	3.	In the top toolbar click Run (NOT the ▶ icon) → Kaggle Jupyter Server  
	4.	Start the session  
	5.	In the popup, find “Manually connect an existing notebook” → click “VSCode Compatible URL” and copy the URL  
	6.	ATTENTION: Do NOT close that browser tab for the entire computation  
	7.	In VS Code, open the same .ipynb notebook  
	8.	Click the kernel name (top-right) → Select Another Kernel  
	9.	Choose Existing Jupyter Server…
	10.	Paste the URL
	11.	Confirm
