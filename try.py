import numpy as np

def auction_bids(game_info, current_info, last_auction_result, player_information):
    avg_value = 1 / game_info['Total_Number_Items']
    max_bid = last_auction_result['winning_bid']
    min_bid = last_auction_result['min']
    general_avg_bid = last_auction_result['total']/game_info['Number_Robots']
    ratio = max_bid / last_auction_result['vp']

    value_bid = current_info['vp'] * ratio
    max_value = 1 - min_bid
    if current_info['Remaining_Number_Items'] > 0:
        avg_bid = current_info['remaining_budget'] / current_info['Remaining_Number_Items'] 
    else:
        avg_bid = 0

    bid_value = min(value_bid,avg_bid,max_value)
    return bid_value


game_info = {'Round_Number': 1, 'Total_Number_Items': 20, 'Number_Robots': 5}

current_info = {'Remaining_Number_Items': 17, 'vp': 0.6, 'remaining_budget':0.8 }

last_auction_result = {'winner': 'Robot_1', 'winning_bid': 0.5, 'vp': 0.7, 'total': 1.2, 'min': 0.1}

player_information = {}

result = auction_bids(game_info, current_info, last_auction_result, player_information)

import pdb; pdb.set_trace()