#pragma once

// VkMat::cstep compte des éléments packés, jamais des scalaires ni des octets.
uint frontier_index(uint pixel, uint channel, uint pack, uint cstep)
{
    return pack == 4 ? ((channel >> 2) * cstep + pixel) * 4 + (channel & 3)
                     : channel * cstep + pixel;
}
