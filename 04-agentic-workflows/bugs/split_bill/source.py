def split_bill(total_cents, people):
    share = total_cents // people
    return [share] * people
