import pickle
from flask import Flask,request,jsonify,render_template
import numpy as np
# import pandas as pd
# from sklearn.preprocessing import StandardScaler

application =Flask(__name__)
app=application

# import ridge regression and standard scaler pickle
ridge_model=pickle.load(open('models/ridge.pkl','rb'))
scaler=pickle.load(open('models/scaler.pkl','rb'))

@app.route('/')
def index():
    return render_template('index.html')
# What it will do is that it will find templates folder and then look for index.html file

@app.route('/predictdata',methods=['GET','POST'])
def predict_datapoint():
    if request.method == 'POST':
        try:
            # get data from form
            Temperature = float(request.form['Temperature'])
            RH = float(request.form['RH'])
            Ws = float(request.form['Ws'])
            Rain = float(request.form['Rain'])
            FFMC = float(request.form['FFMC'])
            DMC = float(request.form['DMC'])
            # DC = float(request.form['DC'])
            ISI = float(request.form['ISI'])
            Classes = int(request.form['Classes'])
            Region = int(request.form['Region'])

            # make numpy array
            input_data = np.array([[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]])

            # scale the input
            scaled_data = scaler.transform(input_data)

            # make prediction
            prediction = ridge_model.predict(scaled_data)[0]

            # return render_template('home.html', result=round(prediction, 2))
            return render_template('home.html', result=prediction)

        except Exception as e:
            # Display error message on page
            return render_template('home.html', result=f"Error: {str(e)}")
    else:
        return render_template('home.html')

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000)
