from flask import Flask, render_template,request
import pickle

app=Flask(__name__)
#load the model
with open('pastry_model.sav', 'rb') as f:
    model_pastry = pickle.load(f)
with open('z_scratch_model.pkl', 'rb') as f:
    model_z_scratch = pickle.load(f)
with open('k_scratch_model .pkl', 'rb') as f:
    model_k_scratch = pickle.load(f)
with open('stains_model.pkl', 'rb') as f:
    model_stains = pickle.load(f)
with open('dirtiness_model.pkl', 'rb') as f:
    model_dirtiness = pickle.load(f)
with open('bumps_model.pkl', 'rb') as f:
    model_bumps = pickle.load(f)
with open('other_faults_model.pkl', 'rb') as f:
    model_faults_model = pickle.load(f)


@app.route('/')
def home():
    result_pastry=''
    result_z_scratch=''
    result_k_scratch=''
    result_stains=''
    result_dirtiness=''
    result_bumps=''
    result_other_faults=''
    return render_template('index.html',**locals())

@app.route('/predict',methods=['POST'])
def predict():
    X_Minimum = float(request.form['X_Minimum'])
    X_Maximum = float(request.form['X_Maximum'])
    Y_Minimum = float(request.form['Y_Minimum'])
    Y_Maximum = float(request.form['Y_Maximum'])
    Pixels_Areas = float(request.form['Pixels_Areas'])
    
    X_Perimeter = float(request.form['X_Perimeter'])
    Y_Perimeter = float(request.form['Y_Perimeter'])
    Sum_of_Luminosity = float(request.form['Sum_of_Luminosity'])
    Minimum_of_Luminosity = float(request.form['Minimum_of_Luminosity'])
    Maximum_of_Luminosity = float(request.form['Maximum_of_Luminosity'])
    
    Length_of_Conveyer = float(request.form['Length_of_Conveyer'])
    TypeOfSteel_A300= float(request.form['TypeOfSteel_A300'])
    TypeOfSteel_A400 = float(request.form['TypeOfSteel_A400'])
    Steel_Plate_Thickness = float(request.form['Steel_Plate_Thickness'])
    Edges_Index = float(request.form['Edges_Index'])
    
    Empty_Index = float(request.form['Empty_Index'])
    Square_Index = float(request.form['Square_Index'])
    Outside_X_Index = float(request.form['Outside_X_Index'])
    Edges_X_Index = float(request.form['Edges_X_Index'])
    Edges_Y_Index = float(request.form['Edges_Y_Index'])
    
    Outside_Global_Index= float(request.form['Outside_Global_Index'])
    LogOfAreas= float(request.form['LogOfAreas'])
    Log_X_Index = float(request.form['Log_X_Index'])
    Log_Y_Index = float(request.form['Log_Y_Index'])
    Orientation_Index = float(request.form['Orientation_Index'])
    
    Luminosity_Index = float(request.form['Luminosity_Index'])
    SigmoidOfAreas= float(request.form['SigmoidOfAreas'])
    
    result_pastry= model_pastry.predict([[X_Minimum, X_Maximum, Y_Minimum, Y_Maximum, Pixels_Areas, X_Perimeter, Y_Perimeter, Sum_of_Luminosity, Minimum_of_Luminosity,
                            Maximum_of_Luminosity, Length_of_Conveyer, TypeOfSteel_A300, TypeOfSteel_A400, Steel_Plate_Thickness, Edges_Index,
                            Empty_Index, Square_Index, Outside_X_Index, Edges_X_Index, Edges_Y_Index, Outside_Global_Index, LogOfAreas,
                            Log_X_Index, Log_Y_Index, Orientation_Index, Luminosity_Index, SigmoidOfAreas]])[0]
    result_z_scratch= model_z_scratch.predict([[X_Minimum, X_Maximum, Y_Minimum, Y_Maximum, Pixels_Areas, X_Perimeter, Y_Perimeter, Sum_of_Luminosity, Minimum_of_Luminosity,
                            Maximum_of_Luminosity, Length_of_Conveyer, TypeOfSteel_A300, TypeOfSteel_A400, Steel_Plate_Thickness, Edges_Index,
                            Empty_Index, Square_Index, Outside_X_Index, Edges_X_Index, Edges_Y_Index, Outside_Global_Index, LogOfAreas,
                            Log_X_Index, Log_Y_Index, Orientation_Index, Luminosity_Index, SigmoidOfAreas]])[0]
    result_k_scratch= model_k_scratch.predict([[X_Minimum, X_Maximum, Y_Minimum, Y_Maximum, Pixels_Areas, X_Perimeter, Y_Perimeter, Sum_of_Luminosity, Minimum_of_Luminosity,
                            Maximum_of_Luminosity, Length_of_Conveyer, TypeOfSteel_A300, TypeOfSteel_A400, Steel_Plate_Thickness, Edges_Index,
                            Empty_Index, Square_Index, Outside_X_Index, Edges_X_Index, Edges_Y_Index, Outside_Global_Index, LogOfAreas,
                            Log_X_Index, Log_Y_Index, Orientation_Index, Luminosity_Index, SigmoidOfAreas]])[0]
    result_stains= model_stains.predict([[X_Minimum, X_Maximum, Y_Minimum, Y_Maximum, Pixels_Areas, X_Perimeter, Y_Perimeter, Sum_of_Luminosity, Minimum_of_Luminosity,
                            Maximum_of_Luminosity, Length_of_Conveyer, TypeOfSteel_A300, TypeOfSteel_A400, Steel_Plate_Thickness, Edges_Index,
                            Empty_Index, Square_Index, Outside_X_Index, Edges_X_Index, Edges_Y_Index, Outside_Global_Index, LogOfAreas,
                            Log_X_Index, Log_Y_Index, Orientation_Index, Luminosity_Index, SigmoidOfAreas]])[0]
    result_dirtiness= model_dirtiness.predict([[X_Minimum, X_Maximum, Y_Minimum, Y_Maximum, Pixels_Areas, X_Perimeter, Y_Perimeter, Sum_of_Luminosity, Minimum_of_Luminosity,
                            Maximum_of_Luminosity, Length_of_Conveyer, TypeOfSteel_A300, TypeOfSteel_A400, Steel_Plate_Thickness, Edges_Index,
                            Empty_Index, Square_Index, Outside_X_Index, Edges_X_Index, Edges_Y_Index, Outside_Global_Index, LogOfAreas,
                            Log_X_Index, Log_Y_Index, Orientation_Index, Luminosity_Index, SigmoidOfAreas]])[0]
    result_bumps= model_bumps.predict([[X_Minimum, X_Maximum, Y_Minimum, Y_Maximum, Pixels_Areas, X_Perimeter, Y_Perimeter, Sum_of_Luminosity, Minimum_of_Luminosity,
                            Maximum_of_Luminosity, Length_of_Conveyer, TypeOfSteel_A300, TypeOfSteel_A400, Steel_Plate_Thickness, Edges_Index,
                            Empty_Index, Square_Index, Outside_X_Index, Edges_X_Index, Edges_Y_Index, Outside_Global_Index, LogOfAreas,
                            Log_X_Index, Log_Y_Index, Orientation_Index, Luminosity_Index, SigmoidOfAreas]])[0]
    result_other_faults= model_faults_model.predict([[X_Minimum, X_Maximum, Y_Minimum, Y_Maximum, Pixels_Areas, X_Perimeter, Y_Perimeter, Sum_of_Luminosity, Minimum_of_Luminosity,
                            Maximum_of_Luminosity, Length_of_Conveyer, TypeOfSteel_A300, TypeOfSteel_A400, Steel_Plate_Thickness, Edges_Index,
                            Empty_Index, Square_Index, Outside_X_Index, Edges_X_Index, Edges_Y_Index, Outside_Global_Index, LogOfAreas,
                            Log_X_Index, Log_Y_Index, Orientation_Index, Luminosity_Index, SigmoidOfAreas]])[0]
    
    
    return render_template('index.html',**locals())
      

if __name__ == '__main__':
    app.run(debug=True)