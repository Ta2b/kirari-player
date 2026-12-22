# The chain plan alone: linked to kirari::chain_plan without the player, so that a rule that reaches into the
# player fails to link here.
kirari_add_unit_tests(chain_plan
  SOURCES plan_rules_test.cpp cut_book_test.cpp shot_plan_test.cpp reference_card_test.cpp)
