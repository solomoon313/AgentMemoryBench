## navigate_to_location
Given that you are in a room, this workflow moves the agent to a specific location (cabinet, countertop, drawer, fridge, etc.).
[go to {target-location}]

## examine_location
Given that you are at a specific location, this workflow inspects the items present there.
[examine {target-location}]

## take_item_from_location
Given that you are at a location with an item, this workflow picks up the item.
[take {item-name} from {source-location}]

## open_cabinet
Given that a cabinet is closed, this workflow opens it to reveal its contents.
[open {cabinet-number}]

## cool_item_with_fridge
Given that you have an item and are at the fridge, this workflow cools the item.
[cool {item-name} with fridge 1]

## heat_item_with_microwave
Given that you have an item and are at the microwave, this workflow heats the item.
[heat {item-name} with microwave 1]

## put_item_on_location
Given that you have an item and are at a destination location, this workflow places the item there.
[put {item-name} in/on {destination-location}]
