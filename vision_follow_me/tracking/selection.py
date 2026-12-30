"""Initial target selection independent of the motion controller."""


def largest_person(observations):
    def area(person):
        left, top, right, bottom = person.box
        return (right - left) * (bottom - top)

    return max(observations, key=area, default=None)
