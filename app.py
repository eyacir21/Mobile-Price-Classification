import gradio as gr
import pandas as pd
import pickle
import numpy as np


with open("best_model.pkl", "rb") as f:
    model = pickle.load(f)


def predict_price_range(
        battery_power, blue, clock_speed, dual_sim, fc, four_g,
        int_memory, m_dep, mobile_wt, n_cores, pc, px_height,
        px_width, ram, sc_h, sc_w, talk_time, three_g,
        touch_screen, wifi
):
    data = pd.DataFrame([{
        "battery_power": battery_power,
        "blue": blue,
        "clock_speed": clock_speed,
        "dual_sim": dual_sim,
        "fc": fc,
        "four_g": four_g,
        "int_memory": int_memory,
        "m_dep": m_dep,
        "mobile_wt": mobile_wt,
        "n_cores": n_cores,
        "pc": pc,
        "px_height": px_height,
        "px_width": px_width,
        "ram": ram,
        "sc_h": sc_h,
        "sc_w": sc_w,
        "talk_time": talk_time,
        "three_g": three_g,
        "touch_screen": touch_screen,
        "wifi": wifi
    }])


    data["pixel_area"] = data["px_height"] * data["px_width"]
    data["screen_area"] = data["sc_h"] * data["sc_w"]

    pred = model.predict(data)[0]

    label_map = {
        0: "Low Cost (Below 15,000 taka)",
        1: "Medium Cost (15,001 - 40,000 taka)",
        2: "High Cost (40,001 - 80,000 tak)",
        3: "Very High Cost (Over 80,000 taka)"
    }

    return label_map[pred]

demo = gr.Interface(
    fn = predict_price_range,
    inputs=[
        gr.Number(label="battery_power (mAh)"),
        gr.Radio([0,1], label="blue (Bluetooth)"),
        gr.Number(label="clock_speed"),
        gr.Radio([0,1], label="dual_sim"),
        gr.Number(label="fc (Front Camera MP)"),
        gr.Radio([0,1], label="four_g"),
        gr.Number(label="int_memory (GB)"),
        gr.Number(label="m_dep (Mobile Depth)"),
        gr.Number(label="mobile_wt"),
        gr.Number(label="n_cores"),
        gr.Number(label="pc (Primary Camera MP)"),
        gr.Number(label="px_height"),
        gr.Number(label="px_width"),
        gr.Number(label="ram (MB)"),
        gr.Number(label="sc_h"),
        gr.Number(label="sc_w"),
        gr.Number(label="talk_time"),
        gr.Radio([0,1], label="three_g"),
        gr.Radio([0,1], label="touch_screen"),
        gr.Radio([0,1], label="wifi"),
    ],

outputs=gr.Textbox(label="Predicted Price Range"),
title="📱 Mobile Price Range Prediction",
description="Note: For Yes/No fields, 0 = No and 1 = Yes.\n\nEnter mobile specifications and get predicted price range (0-3)."
)


if __name__ == "__main__":
    demo.launch()